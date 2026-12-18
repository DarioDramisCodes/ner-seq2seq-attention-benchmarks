import json
from pathlib import Path
from src.paths import CONFIG_PATH


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Loads benchmark configuration from JSON and converts label_map keys to integers."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    config["label_map"] = {int(k): v for k, v in config["label_map"].items()}
    return config
