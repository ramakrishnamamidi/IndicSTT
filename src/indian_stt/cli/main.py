"""
Command-line interface for Indian STT system.

Provides commands for:
- Transcribing audio files
- Starting the API server
- Training models
- Evaluating models
"""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from indian_stt import __version__
from indian_stt.config.settings import get_settings
from indian_stt.core.inference import TranscriptionEngine
from indian_stt.utils.logging import setup_logging

app = typer.Typer(
    name="indian-stt",
    help="Indian Speech-to-Text CLI",
    add_completion=False,
)

console = Console()


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        console.print(f"Indian STT version: {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-v",
        callback=version_callback,
        is_eager=True,
        help="Show version and exit",
    ),
) -> None:
    """Indian Speech-to-Text CLI."""
    pass


@app.command()
def transcribe(
    input_path: Path = typer.Argument(
        ...,
        help="Path to audio file or directory",
        exists=True,
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output file path (defaults to stdout)",
    ),
    language: Optional[str] = typer.Option(
        None,
        "--language",
        "-l",
        help="Language code (e.g., 'hi', 'ta')",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Model name to use",
    ),
    device: Optional[str] = typer.Option(
        None,
        "--device",
        "-d",
        help="Device to use (cuda, cpu)",
    ),
    beam_size: int = typer.Option(
        5,
        "--beam-size",
        "-b",
        help="Beam size for decoding",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to config file",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Enable verbose logging",
    ),
) -> None:
    """
    Transcribe audio file(s).
    
    Examples:
        indian-stt transcribe audio.wav
        indian-stt transcribe audio.wav -l hi -o transcript.txt
        indian-stt transcribe audio_dir/ -l hi
    """
    # Setup logging
    log_level = "DEBUG" if verbose else "INFO"
    setup_logging(default_level=log_level)
    
    # Load settings
    settings = get_settings(config_path=config)
    
    # Override device if specified
    if device:
        settings.inference.device = device
    
    # Initialize engine
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task(description="Initializing engine...", total=None)
        engine = TranscriptionEngine(settings=settings, device=device)
    
    # Get audio files
    if input_path.is_file():
        audio_files = [input_path]
    else:
        audio_files = list(input_path.glob("**/*.wav")) + \
                     list(input_path.glob("**/*.mp3")) + \
                     list(input_path.glob("**/*.m4a"))
    
    if not audio_files:
        console.print("[red]No audio files found![/red]")
        raise typer.Exit(1)
    
    console.print(f"[green]Found {len(audio_files)} audio file(s)[/green]")
    
    # Transcribe
    results = []
    
    with Progress(console=console) as progress:
        task = progress.add_task(
            "[cyan]Transcribing...",
            total=len(audio_files),
        )
        
        for audio_file in audio_files:
            try:
                result = engine.transcribe_file(
                    audio_path=audio_file,
                    language=language,
                    model_name=model,
                    beam_size=beam_size,
                )
                
                results.append({
                    "file": audio_file.name,
                    "text": result.text,
                    "language": result.language,
                    "duration": result.duration,
                    "processing_time": result.processing_time,
                })
                
            except Exception as e:
                console.print(f"[red]Error transcribing {audio_file}: {e}[/red]")
            
            progress.update(task, advance=1)
    
    # Output results
    if output:
        with open(output, "w", encoding="utf-8") as f:
            for result in results:
                f.write(f"{result['file']}: {result['text']}\n")
        console.print(f"[green]Results saved to {output}[/green]")
    else:
        # Print to console
        table = Table(title="Transcription Results")
        table.add_column("File", style="cyan")
        table.add_column("Text", style="green")
        table.add_column("Duration", justify="right")
        table.add_column("Time", justify="right")
        
        for result in results:
            table.add_row(
                result["file"],
                result["text"][:50] + "..." if len(result["text"]) > 50 else result["text"],
                f"{result['duration']:.2f}s",
                f"{result['processing_time']:.2f}s",
            )
        
        console.print(table)


@app.command()
def serve(
    host: str = typer.Option(
        "0.0.0.0",
        "--host",
        help="Server host",
    ),
    port: int = typer.Option(
        8000,
        "--port",
        "-p",
        help="Server port",
    ),
    workers: int = typer.Option(
        1,
        "--workers",
        "-w",
        help="Number of worker processes",
    ),
    reload: bool = typer.Option(
        False,
        "--reload",
        help="Enable auto-reload (dev mode)",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to config file",
    ),
) -> None:
    """
    Start the API server.
    
    Examples:
        indian-stt serve
        indian-stt serve --port 8080 --workers 4
        indian-stt serve --reload  # Development mode
    """
    import uvicorn
    
    console.print(f"[green]Starting server on {host}:{port}[/green]")
    
    uvicorn.run(
        "indian_stt.serving.api:app",
        host=host,
        port=port,
        workers=workers,
        reload=reload,
    )


@app.command()
def languages() -> None:
    """
    List available languages.
    """
    settings = get_settings()
    engine = TranscriptionEngine(settings=settings)
    
    table = Table(title="Available Languages")
    table.add_column("Code", style="cyan")
    table.add_column("Name", style="green")
    table.add_column("Model", style="yellow")
    
    for lang_code in engine.list_available_languages():
        info = engine.get_language_info(lang_code)
        table.add_row(
            info["code"],
            info["name"],
            info["model"],
        )
    
    console.print(table)


@app.command()
def download_model(
    model_name: str = typer.Argument(
        ...,
        help="Model name (e.g., 'ai4bharat/indicwav2vec')",
    ),
    cache_dir: Optional[Path] = typer.Option(
        None,
        "--cache-dir",
        help="Cache directory",
    ),
) -> None:
    """
    Download and cache a model.
    
    Examples:
        indian-stt download-model ai4bharat/indicwav2vec
    """
    from indian_stt.config.settings import ModelConfig
    from indian_stt.core.models import ModelLoader
    
    cache_dir = cache_dir or Path("./models")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task(description=f"Downloading {model_name}...", total=None)
        
        model_config = ModelConfig(
            name=model_name,
            cache_dir=cache_dir,
        )
        
        ModelLoader.load_model(model_config)
    
    console.print(f"[green]Model downloaded to {cache_dir}[/green]")


@app.command()
def info() -> None:
    """
    Show system information.
    """
    import torch
    
    from indian_stt.config.settings import get_settings
    
    settings = get_settings()
    
    table = Table(title="System Information")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Version", __version__)
    table.add_row("PyTorch Version", torch.__version__)
    table.add_row("CUDA Available", str(torch.cuda.is_available()))
    if torch.cuda.is_available():
        table.add_row("CUDA Version", torch.version.cuda)
        table.add_row("GPU Count", str(torch.cuda.device_count()))
    table.add_row("Default Device", settings.inference.device)
    table.add_row("Model Cache", str(settings.model.cache_dir))
    table.add_row("Default Language", settings.default_language)
    
    console.print(table)


if __name__ == "__main__":
    app()
