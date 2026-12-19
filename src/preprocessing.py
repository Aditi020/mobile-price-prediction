"""Cleaning + encoding -> data/processed/cleaned_data.csv.

Parsing rules tailored to Processed_Flipdata.csv:
  Prize          "7,299"      -> 7299.0   (float)
  Battery_       6000         -> 6000.0
  Memory         64 / 128     -> int (GB)
  RAM            4 / 6 / 8    -> int (GB)
  Rear Camera    "50MP"       -> 50.0     (float MP)
  Front Camera   "16MP"       -> 16.0
  AI Lens        0 / 1        -> int
  Mobile Height  16.76        -> float (cm)
  Model / Colour / Processor_ -> categorical strings (kept as-is;
                                  one-hot happens inside the model Pipeline)
"""
from pathlib import Path
import re
import pandas as pd
import numpy as np

from src.data_loader import load_raw, CLEANED_PATH, TARGET_COL


def _parse_price(s: pd.Series) -> pd.Series:
    return (s.astype(str)
             .str.replace(",", "", regex=False)
             .str.replace("?", "", regex=False)
             .str.strip()
             .replace({"nan": np.nan, "": np.nan})
             .astype(float))


def _parse_mp(s: pd.Series) -> pd.Series:
    """'13MP' -> 13.0 ; handles '0MP' -> 0.0 ; NaN-safe."""
    return (s.astype(str)
             .str.extract(r"(\d+\.?\d*)")[0]
             .astype(float))


def _to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def clean(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Run full cleaning pipeline and return cleaned dataframe."""
    if df is None:
        df = load_raw()

    df = df.copy()

    # --- parse numeric-ish string columns ---
    df["Prize"]        = _parse_price(df["Prize"])
    df["Rear Camera"]  = _parse_mp(df["Rear Camera"])
    df["Front Camera"] = _parse_mp(df["Front Camera"])

    for col in ["Memory", "RAM", "Battery_", "AI Lens", "Mobile Height"]:
        df[col] = _to_numeric(df[col])

    # --- categorical columns: strip whitespace, lower-case for consistency ---
    for col in ["Model", "Colour", "Processor_"]:
        df[col] = (df[col].astype(str)
                          .str.strip()
                          .str.replace(r"\s+", " ", regex=True))

    # --- drop rows with no target (can't learn from them) ---
    df = df.dropna(subset=[TARGET_COL])

    # --- drop rows where critical features are missing ---
    critical = ["Memory", "RAM", "Battery_"]
    df = df.dropna(subset=critical)

    # --- reset index ---
    df = df.reset_index(drop=True)
    return df


def save_cleaned(df: pd.DataFrame, path: Path = CLEANED_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def run() -> pd.DataFrame:
    """End-to-end: load -> clean -> save. Called from notebook 02."""
    df = clean()
    save_cleaned(df)
    print(f"Cleaned dataframe: {df.shape[0]} rows x {df.shape[1]} cols")
    print(f"Saved -> {CLEANED_PATH}")
    return df


if __name__ == "__main__":
    run()
