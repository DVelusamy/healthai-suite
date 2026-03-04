from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from core.commons.logger import get_logger

log = get_logger(__name__)


# ── helpers ────────────────────────────────────────────────────────────

def scan_nih_images(raw_dir: str | Path) -> pd.DataFrame:
    """Scan the NIH images folder and return a DataFrame[path, filename]."""
    images_dir = Path(raw_dir) / "images"
    files = sorted(images_dir.glob("*.png"))
    log.info("Scanned %d .png files in %s", len(files), images_dir)
    return pd.DataFrame({
        "path": [str(f) for f in files],
        "filename": [f.name for f in files],
    })


def load_nih_labels(raw_dir: str | Path) -> pd.DataFrame:
    """Load Data_Entry_2017_v2020.csv and return it as a DataFrame."""
    csv_path = Path(raw_dir) / "Data_Entry_2017_v2020.csv"
    df = pd.read_csv(csv_path)
    log.info("Loaded labels: %d rows, columns=%s", len(df), list(df.columns))
    return df


def build_master(raw_dir: str | Path, out_csv: str | Path) -> int:
    """Join scanned images with labels and save as nih_master.csv.

    Returns the number of rows in the master DataFrame.
    """
    images_df = scan_nih_images(raw_dir)
    labels_df = load_nih_labels(raw_dir)

    master = images_df.merge(
        labels_df,
        left_on="filename",
        right_on="Image Index",
        how="inner",
    )

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(out_csv, index=False)
    log.info("Saved master CSV: %s  (%d rows, %d cols)",
             out_csv, len(master), len(master.columns))
    return len(master)


def split_master(
    master_csv: str | Path,
    out_csv: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    random_state: int = 42,
) -> dict[str, int]:
    """Add a train/val/test split column to the master CSV.

    Saves as nih_master_split.csv and returns split counts.
    """
    df = pd.read_csv(master_csv)

    # first split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df, train_size=train_ratio, random_state=random_state,
    )

    # second split: val vs test (equal halves of the remainder)
    relative_val = val_ratio / (1 - train_ratio)
    val_df, test_df = train_test_split(
        temp_df, train_size=relative_val, random_state=random_state,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    result = pd.concat([train_df, val_df, test_df], ignore_index=True)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_csv, index=False)

    counts = result["split"].value_counts().to_dict()
    log.info("Split counts: %s  → %s", counts, out_csv)
    return counts
