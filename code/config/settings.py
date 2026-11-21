
"""Central configuration for the FracAtlas rebuild."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_LINK_FILE = PROJECT_ROOT / "data" / "dataset_link.txt"


def resolve_dataset_root() -> Path:
    """Resolve dataset root from environment or dataset_link.txt."""

    env_path = os.environ.get("FRACATLAS_DATASET_ROOT")

    if env_path:
        return Path(env_path).expanduser()

    if not DATA_LINK_FILE.is_file():
        raise FileNotFoundError(
            f"Dataset pointer not found: {DATA_LINK_FILE}"
        )

    lines = DATA_LINK_FILE.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    for index, line in enumerate(lines):
        if line.strip().upper() == "DATASET ROOT:":
            for candidate in lines[index + 1:]:
                candidate = candidate.strip()
                if candidate:
                    return Path(candidate).expanduser()

    raise ValueError(
        "DATASET ROOT entry not found in dataset_link.txt"
    )


DATASET_ROOT = resolve_dataset_root()

DATASET_CSV = DATASET_ROOT / "dataset.csv"

FRACTURED_DIR = DATASET_ROOT / "images" / "Fractured"

NON_FRACTURED_DIR = DATASET_ROOT / "images" / "Non_fractured"

MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

AUDIT_DIR = PROJECT_ROOT / "data" / "audit"

RESULTS_DIR = PROJECT_ROOT / "results"


def validate_dataset_paths():
    """Check required source paths without modifying anything."""

    required = {
        "Dataset root": DATASET_ROOT,
        "Dataset CSV": DATASET_CSV,
        "Fractured directory": FRACTURED_DIR,
        "Non-fractured directory": NON_FRACTURED_DIR,
    }

    errors = []

    for name, path in required.items():
        if not path.exists():
            errors.append(f"{name} missing: {path}")

    if errors:
        raise FileNotFoundError("\n".join(errors))

    return True


def resolve_dataset_path(value: str | Path) -> Path:
    """Resolve a dataset image path using the configured dataset root.

    Absolute paths remain absolute for backward compatibility.
    Relative paths are resolved against DATASET_ROOT.
    Both Windows and POSIX relative separators are accepted.
    """
    raw_value = str(value).strip()

    if not raw_value:
        raise ValueError("Dataset image path is empty.")

    candidate = Path(
        raw_value.replace("\\", "/")
    ).expanduser()

    if candidate.is_absolute():
        return candidate

    return (DATASET_ROOT / candidate).resolve()
