"""Entry point for launching the Tinkerbirds PyQt application."""

from pathlib import Path

from tinkerbirds.gui import run_app


if __name__ == "__main__":
    config = Path("config/flat_whistle_detector.json")
    raise SystemExit(run_app(default_config=config if config.exists() else None))
