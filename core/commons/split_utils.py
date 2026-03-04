import pandas as pd
from sklearn.model_selection import train_test_split

from core.commons.logger import get_logger

log = get_logger(__name__)


def split_dataframe(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into train / validation / test sets.

    Returns (train_df, val_df, test_df).
    """
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df[target_col],
    )

    # carve validation from train
    relative_val = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_df,
        test_size=relative_val,
        random_state=random_state,
        stratify=train_df[target_col],
    )

    log.info(
        "Split sizes — train: %d, val: %d, test: %d",
        len(train_df), len(val_df), len(test_df),
    )
    return train_df, val_df, test_df
