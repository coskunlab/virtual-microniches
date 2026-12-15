"""Project paths and YAML config loading."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def paths() -> dict:
    """config/paths.yaml with relative entries resolved against the project root."""
    p = load_yaml(ROOT / "config" / "paths.yaml")
    return {k: (Path(v) if Path(v).is_absolute() else ROOT / v) for k, v in p.items()}


def dataset_config(name: str) -> dict:
    return load_yaml(ROOT / "config" / "datasets" / f"{name}.yaml")


def list_datasets() -> list:
    return sorted(p.stem for p in (ROOT / "config" / "datasets").glob("*.yaml"))
