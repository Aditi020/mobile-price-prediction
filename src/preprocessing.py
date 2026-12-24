"""Cleaning steps: raw CSV -> data/processed/cleaned_data.csv.

Only row-level cleaning happens here (parsing, typos, removing non-smartphones).
Anything learned from the data (scaling, encoding, imputing) happens later,
inside the model pipeline, after the train/test split.
"""
import numpy as np
import pandas as pd

from src.data_loader import load_raw, CLEANED_PATH, TARGET_COL

MIN_BATTERY = 2000   # mAh, below this the phone is a feature phone
MIN_HEIGHT = 12      # cm, below this the phone is a feature phone
MAX_HEIGHT = 30      # cm, above this the value is a typing error
BRAND_FIXES = {"i": "i kall", "micromax1": "micromax"}
NUMBER_COLS = ["Memory", "RAM", "Battery_", "AI Lens", "Mobile Height"]


def parse_price(s: pd.Series) -> pd.Series:
    """'7,299' -> 7299.0"""
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(),
                         errors="coerce")


def parse_mp(s: pd.Series) -> pd.Series:
    """'13MP' -> 13.0"""
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")


def tidy_text(s: pd.Series) -> pd.Series:
    """Trim spaces and collapse repeated spaces."""
    return s.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


def clean_processor(s: pd.Series) -> pd.Series:
    """Same chip, same spelling: lower case, remove junk characters and filler words."""
    out = (tidy_text(s)
           .str.replace(r"_x[0-9a-fA-F]{4}_", "", regex=True)
           .str.encode("ascii", "ignore").str.decode("ascii")
           .str.lower()
           .str.replace(r"\(\s*\d+\s*nm\s*\)", "", regex=True)
           .str.replace(r"[()]", " ", regex=True)
           .str.replace(r"\b(meditek|mtk)\b", "mediatek", regex=True)
           .str.replace(r"\b(processor|mobile platform|octa[- ]?core)\b", "", regex=True)
           .str.replace(r"\s+", " ", regex=True)
           .str.strip(" ,/-"))
    return out.replace("", "unknown")


def brand_from_model(model: pd.Series) -> pd.Series:
    """First word of the model name, lower case, with two known spelling fixes."""
    first = model.astype(str).str.strip().str.split().str[0].str.lower()
    return first.replace(BRAND_FIXES)


def find_removable_rows(df: pd.DataFrame) -> pd.Series:
    """Reason for removing each row (empty text means the row stays)."""
    reasons = np.select(
        [df["Colour"].str.contains(")", regex=False),
         df["Battery_"] < MIN_BATTERY,
         df["Mobile Height"] < MIN_HEIGHT],
        ["broken text in Colour",
         "feature phone (battery below 2000 mAh)",
         "feature phone (height below 12 cm)"],
        default="")
    return pd.Series(reasons, index=df.index)


def fix_height(df: pd.DataFrame) -> pd.DataFrame:
    """Replace heights above 30 cm with the height of the same model's other rows."""
    df = df.copy()
    bad = df["Mobile Height"] > MAX_HEIGHT
    good = df.loc[~bad].groupby("Model")["Mobile Height"].median()
    df.loc[bad, "Mobile Height"] = df.loc[bad, "Model"].map(good)
    return df


def _parse_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TARGET_COL] = parse_price(df[TARGET_COL])
    df["Rear Camera"] = parse_mp(df["Rear Camera"])
    df["Front Camera"] = parse_mp(df["Front Camera"])
    for col in NUMBER_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["Model", "Colour"]:
        df[col] = tidy_text(df[col])
    df["Processor_"] = clean_processor(df["Processor_"])
    return df


def clean(df: pd.DataFrame | None = None, return_removed: bool = False):
    """Full cleaning. Returns the clean data (and the removed rows if asked)."""
    df = _parse_columns(load_raw() if df is None else df)
    reasons = find_removable_rows(df)
    removed = df[reasons != ""].assign(Reason=reasons[reasons != ""])
    df = fix_height(df[reasons == ""])
    df = df.dropna(subset=[TARGET_COL]
                   ).drop_duplicates().reset_index(drop=True)
    return (df, removed) if return_removed else df


def find_issues(raw: pd.DataFrame) -> pd.DataFrame:
    """Count the problems in the raw data (used in the exploration section)."""
    p = _parse_columns(raw)
    spellings = raw["Model"].astype(str).str.split().str[0]
    mixed_case = spellings.groupby(spellings.str.lower()).nunique().gt(1).sum()
    issues = {
        "Price stored as text with commas": raw[TARGET_COL].astype(str).str.contains(",").sum(),
        "Camera stored as text (for example 13MP)": raw["Rear Camera"].astype(str).str.contains("MP").sum(),
        "Feature phones (battery below 2000 mAh or height below 12 cm)":
            ((p["Battery_"] < MIN_BATTERY) |
             (p["Mobile Height"] < MIN_HEIGHT)).sum(),
        "Broken text in Colour (stray bracket)": raw["Colour"].astype(str).str.contains(")", regex=False).sum(),
        "Mobile height above 30 cm (typing error)": (p["Mobile Height"] > MAX_HEIGHT).sum(),
        "Brands written in more than one way (case)": mixed_case,
        "Different processor names": raw["Processor_"].nunique(),
    }
    return pd.DataFrame({"Issue": issues.keys(), "Count": issues.values()})


def iqr_limits(s: pd.Series):
    """Lower and upper outlier limits (1.5 x IQR rule)."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def outlier_summary(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Outlier limits and counts for each column (1.5 x IQR rule)."""
    rows = []
    for c in cols:
        low, high = iqr_limits(df[c])
        below, above = int((df[c] < low).sum()), int((df[c] > high).sum())
        rows.append({"Feature": c, "Lower limit": low, "Upper limit": high, "Below": below,
                     "Above": above, "Share of phones (%)": (below + above) / len(df) * 100})
    return pd.DataFrame(rows)


def cap_outliers(s: pd.Series) -> pd.Series:
    """Copy of a column with values pulled back to the outlier limits."""
    low, high = iqr_limits(s)
    return s.clip(low, high)


def suspect_ram(df: pd.DataFrame) -> pd.DataFrame:
    """Phones with 3 GB RAM or less but a price above 15,000 (possible entry errors)."""
    return df[(df["RAM"] <= 3) & (df[TARGET_COL] > 15000)]


def cleaning_summary(raw: pd.DataFrame, cleaned: pd.DataFrame, removed: pd.DataFrame) -> pd.DataFrame:
    """Before and after table for the cleaning step."""
    def first(s): return s.astype(str).str.strip().str.split().str[0]
    text_cols = [TARGET_COL, "Rear Camera", "Front Camera"]
    rows = [
        ("Rows", len(raw), len(cleaned)),
        ("Columns", raw.shape[1], cleaned.shape[1]),
        ("Number columns stored as text", sum(raw[c].dtype == object or str(raw[c].dtype) == "str" for c in text_cols),
         sum(cleaned[c].dtype == object or str(cleaned[c].dtype) == "str" for c in text_cols)),
        ("Missing values", int(raw.isna().sum().sum()),
         int(cleaned.isna().sum().sum())),
        ("Duplicate rows", int(raw.duplicated().sum()),
         int(cleaned.duplicated().sum())),
        ("Feature phones and broken rows", len(removed),
         int((find_removable_rows(cleaned) != "").sum())),
        ("Heights above 30 cm", int((raw["Mobile Height"] > MAX_HEIGHT).sum()),
         int((cleaned["Mobile Height"] > MAX_HEIGHT).sum())),
        ("Different processor names",
         raw["Processor_"].nunique(), cleaned["Processor_"].nunique()),
        ("Brand spellings", first(raw["Model"]).nunique(
        ), brand_from_model(cleaned["Model"]).nunique()),
    ]
    return pd.DataFrame(rows, columns=["Check", "Before", "After"])


def save_cleaned(df: pd.DataFrame, path=CLEANED_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def run() -> pd.DataFrame:
    """Load, clean and save in one go."""
    df = clean()
    save_cleaned(df)
    print(
        f"Cleaned data: {df.shape[0]} rows x {df.shape[1]} columns -> {CLEANED_PATH}")
    return df


if __name__ == "__main__":
    run()
