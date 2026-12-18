from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.json"


def get_plot_path(filename: str, output_dir: Path | None = None) -> Path:
    """Resolves output artifact path, defaulting to project root directory."""
    target_dir = output_dir if output_dir is not None else ROOT_DIR
    return target_dir / filename
