"""Data loading helpers."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "Processed_Flipdata.csv"
CLEANED_PATH = ROOT / "data" / "processed" / "cleaned_data.csv"

TARGET_COL = "Prize"
DROP_COLS = ["Unnamed: 0"]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw Flipdata CSV and drop the index column."""
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in DROP_COLS if c in df.columns])


def load_cleaned(path: Path = CLEANED_PATH) -> pd.DataFrame:
    """Load the cleaned data saved by preprocessing."""
    return pd.read_csv(path)


def basic_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Small table with type, missing values, unique values and one example per column."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique": df.nunique(),
        "example": df.iloc[0].astype(str),
    })
