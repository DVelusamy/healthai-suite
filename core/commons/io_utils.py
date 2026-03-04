from pathlib import Path

import pandas as pd

from core.commons.logger import get_logger

log = get_logger(__name__)


def read_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read a CSV file and return a DataFrame."""
    path = Path(path)
    log.info("Reading CSV: %s", path)
    return pd.read_csv(path, **kwargs)


def save_csv(df: pd.DataFrame, path: str | Path, **kwargs) -> None:
    """Save a DataFrame to CSV, creating parent dirs if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, **kwargs)
    log.info("Saved CSV: %s  (%d rows)", path, len(df))


def list_raw_files(raw_dir: str | Path, pattern: str = "*") -> list[Path]:
    """Recursively list files in a raw-data directory."""
    return sorted(Path(raw_dir).rglob(pattern))
