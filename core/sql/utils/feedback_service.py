from pathlib import Path

import pandas as pd

from core.commons.logger import get_logger

log = get_logger(__name__)

# Star-rating measures to pivot into columns
STAR_MEASURES = [
    "H_COMP_1_STAR_RATING",   # Nurse communication
    "H_COMP_2_STAR_RATING",   # Doctor communication
    "H_COMP_5_STAR_RATING",   # Staff responsiveness
    "H_COMP_6_STAR_RATING",   # Discharge information
    "H_CLEAN_STAR_RATING",    # Cleanliness
    "H_QUIET_STAR_RATING",    # Quietness
    "H_HSP_RATING_STAR_RATING",  # Overall hospital rating
    "H_RECMND_STAR_RATING",   # Willingness to recommend
    "H_STAR_RATING",          # Summary star rating
]


def load_hcahps(raw_dir: str | Path) -> pd.DataFrame:
    """Load HCAHPS-Hospital.csv."""
    csv_path = Path(raw_dir) / "HCAHPS-Hospital.csv"
    df = pd.read_csv(csv_path, low_memory=False)
    log.info("Loaded HCAHPS: %d rows, %d cols", len(df), len(df.columns))
    return df


def tidy_and_derive(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot star ratings into wide format and derive hcahps_overall score.

    Returns one row per facility with star ratings as numeric columns.
    """
    # filter to star-rating rows only
    star_df = df[df["HCAHPS Measure ID"].isin(STAR_MEASURES)].copy()
    star_df["star_num"] = pd.to_numeric(
        star_df["Patient Survey Star Rating"], errors="coerce",
    )

    # pivot to wide: one row per facility
    wide = star_df.pivot_table(
        index=["Facility ID", "Facility Name", "State"],
        columns="HCAHPS Measure ID",
        values="star_num",
        aggfunc="first",
    ).reset_index()

    # flatten column index
    wide.columns = [
        c[1] if isinstance(c, tuple) and c[1] else c[0] if isinstance(c, tuple) else c
        for c in wide.columns
    ]

    # clean column names: lowercase + underscores
    wide.columns = [
        c.lower().replace(" ", "_").replace("/", "_") for c in wide.columns
    ]

    # drop facilities with no numeric star data at all
    score_cols = [c for c in wide.columns if c.startswith("h_")]
    wide = wide.dropna(subset=score_cols, how="all").reset_index(drop=True)

    # derive overall composite: mean of available star ratings
    wide["hcahps_overall"] = wide[score_cols].mean(axis=1).round(2)

    log.info("Tidied HCAHPS: %d facilities, %d columns", len(wide), len(wide.columns))
    return wide


def state_summary(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Group by state and compute mean scores."""
    score_cols = [c for c in df_clean.columns if c.startswith("h_")]
    score_cols.append("hcahps_overall")

    agg = {c: "mean" for c in score_cols if c in df_clean.columns}
    agg["facility_id"] = "count"

    state_df = (
        df_clean.groupby("state")
        .agg(agg)
        .rename(columns={"facility_id": "hospital_count"})
        .round(2)
        .sort_values("hcahps_overall", ascending=False)
        .reset_index()
    )

    log.info("State summary: %d states", len(state_df))
    return state_df


def preprocess_and_save(
    raw_dir: str | Path,
    out_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full pipeline: load → tidy → state summary → save.

    Returns (df_clean, df_state).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_hcahps(raw_dir)
    df_clean = tidy_and_derive(df)
    df_state = state_summary(df_clean)

    clean_path = out_dir / "hcahps_clean.csv"
    state_path = out_dir / "hcahps_state_means.csv"

    df_clean.to_csv(clean_path, index=False)
    df_state.to_csv(state_path, index=False)

    log.info("Saved %s (%d rows) and %s (%d rows)",
             clean_path, len(df_clean), state_path, len(df_state))
    return df_clean, df_state
