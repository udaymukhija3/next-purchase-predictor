"""CLI command to launch FastAPI server."""

import click
import uvicorn


@click.command()
@click.option(
    "--host",
    type=str,
    default="0.0.0.0",
    help="Host to bind to",
)
@click.option(
    "--port",
    type=int,
    default=8000,
    help="Port to run API on",
)
@click.option(
    "--reload",
    is_flag=True,
    help="Enable auto-reload for development",
)
@click.option(
    "--workers",
    type=int,
    default=1,
    help="Number of worker processes",
)
def main(host: str, port: int, reload: bool, workers: int) -> None:
    """
    Launch the FastAPI REST API server.

    The API provides endpoints for:
    - Real-time predictions (/predict)
    - Batch predictions (/predict/batch)
    - Model information (/model/info)
    - Health checks (/health)

    Examples:
        # Development with auto-reload
        npp-api --reload

        # Production with multiple workers
        npp-api --host 0.0.0.0 --port 8000 --workers 4

    Visit http://localhost:8000/docs for interactive API documentation.
    """
    click.echo(f"Starting API server on http://{host}:{port}")
    click.echo("Interactive docs: http://localhost:8000/docs")
    click.echo("Press Ctrl+C to stop the server")
    click.echo("")

    uvicorn.run(
        "next_purchase_predictor.api:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers if not reload else 1,  # reload doesn't work with multiple workers
        log_level="info",
    )


if __name__ == "__main__":
    main()
