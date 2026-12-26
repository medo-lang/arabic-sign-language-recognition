"""Compatibility entrypoint forwarding to app.py and src.pipeline."""

from app import main
from src.pipeline import get_default_pipeline


def analyze(path, frames=48):
    """Return the top 3 (word, probability) tuples for one video."""
    return get_default_pipeline().analyze_tuples(path, frames=frames)


if __name__ == '__main__':
    main()
