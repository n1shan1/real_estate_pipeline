from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

EXPECTED_COLUMNS = ["location", "price", "area_sqft", "bedrooms", "bathrooms", "source_url"]


def load_raw_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError("Raw JSON must be a list of listing objects")
    return payload


def to_dataframe(raw_rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(raw_rows)
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[EXPECTED_COLUMNS].copy()

    for col in ["price", "area_sqft", "bedrooms", "bathrooms"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["location"] = df["location"].astype("string")
    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    cleaned["location"] = cleaned["location"].fillna("Unknown").str.strip()
    cleaned.loc[cleaned["location"] == "", "location"] = "Unknown"

    for col in ["price", "area_sqft", "bedrooms", "bathrooms"]:
        median_value = cleaned[col].median(skipna=True)
        if np.isnan(median_value):
            median_value = 0.0
        cleaned[col] = cleaned[col].fillna(median_value)

    cleaned["area_sqft"] = cleaned["area_sqft"].clip(lower=100.0)
    cleaned["bedrooms"] = cleaned["bedrooms"].clip(lower=0.0, upper=20.0)
    cleaned["bathrooms"] = cleaned["bathrooms"].clip(lower=0.0, upper=20.0)
    cleaned["price"] = cleaned["price"].clip(lower=1000.0)

    return cleaned


def save_csv(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    LOGGER.info("Saved cleaned CSV with %d rows to %s", len(df), output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean and normalize scraped real estate data")
    parser.add_argument("--input", type=Path, default=Path("artifacts/raw_listings.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/cleaned_listings.csv"))
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    raw_rows = load_raw_json(args.input)
    df = to_dataframe(raw_rows)
    cleaned = clean_dataframe(df)
    save_csv(cleaned, args.output)


if __name__ == "__main__":
    main()
