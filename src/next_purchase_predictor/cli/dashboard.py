"""CLI command to launch Streamlit dashboard."""

import subprocess
import sys
from pathlib import Path

import click


@click.command()
@click.option(
    "--port",
    type=int,
    default=8501,
    help="Port to run dashboard on",
)
@click.option(
    "--host",
    type=str,
    default="localhost",
    help="Host to bind to",
)
def main(port: int, host: str) -> None:
    """
    Launch the Streamlit dashboard.

    The dashboard provides an interactive web interface for:
    - Uploading transaction data
    - Training models
    - Generating predictions
    - Visualizing results

    Example:
        npp-dashboard --port 8501 --host localhost
    """
    dashboard_path = Path(__file__).parent.parent / "dashboard" / "app.py"

    if not dashboard_path.exists():
        click.echo(f"Error: Dashboard not found at {dashboard_path}", err=True)
        sys.exit(1)

    click.echo(f"Starting dashboard on http://{host}:{port}")
    click.echo("Press Ctrl+C to stop the server")

    try:
        subprocess.run(
            [
                "streamlit",
                "run",
                str(dashboard_path),
                "--server.port",
                str(port),
                "--server.address",
                host,
            ],
            check=True,
        )
    except KeyboardInterrupt:
        click.echo("\nShutting down dashboard...")
    except subprocess.CalledProcessError as e:
        click.echo(f"Error running dashboard: {e}", err=True)
        sys.exit(1)
    except FileNotFoundError:
        click.echo(
            "Error: Streamlit not found. Install with: pip install streamlit",
            err=True,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
