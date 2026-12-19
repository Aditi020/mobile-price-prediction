# """Data loading utilities."""
from pathlib import Path
import pandas as pd

RAW_PATH = Path("data") / "raw" / "Processed_Flipdata.csv"
CLEANED_PATH = Path("data") / "processed" / "cleaned_data.csv"

TARGET_COL = "Prize"
DROP_COLS = ["Unnamed: 0"]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw Flipdata CSV, dropping the index column."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    return df


def load_cleaned(path: Path = CLEANED_PATH) -> pd.DataFrame:
    """Load the cleaned dataframe produced by preprocessing."""
    return pd.read_csv(path)


def basic_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Quick profiling table: dtype, nulls, nunique, sample."""
    prof = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "nulls": df.isna().sum(),
        "null_pct": (df.isna().mean() * 100).round(2),
        "nunique": df.nunique(),
        "sample": df.iloc[0].astype(str),
    })
    return prof
