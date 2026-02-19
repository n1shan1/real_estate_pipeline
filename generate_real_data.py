"""
generate_real_data.py
─────────────────────
Converts sklearn's California Housing dataset (1990 US Census, 20,640 real
entries) into the raw_listings.json schema expected by the pipeline.

Mapping
-------
  location      ← nearest major CA city name derived from lat/lon grid
  price         ← MedHouseVal × 100 000  (dataset stores in $100k units)
  area_sqft     ← AveRooms × 250  (rough sqft-per-room estimate)
  bedrooms      ← AveRooms × 0.4  (bedrooms are ~40 % of total rooms)
  bathrooms     ← AveBedrms * 0.6 (1 bath per ~1.7 bedrooms)
  source_url    ← synthetic placeholder
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_california_housing

LOGGER = logging.getLogger(__name__)

# Very rough lat/lon → nearest major CA city lookup
CITIES = [
    ("San Francisco, CA", 37.77, -122.42),
    ("Los Angeles, CA",   34.05, -118.24),
    ("San Diego, CA",     32.72, -117.16),
    ("San Jose, CA",      37.34, -121.89),
    ("Sacramento, CA",    38.58, -121.49),
    ("Fresno, CA",        36.74, -119.77),
    ("Oakland, CA",       37.80, -122.27),
    ("Long Beach, CA",    33.77, -118.19),
    ("Bakersfield, CA",   35.37, -119.02),
    ("Riverside, CA",     33.98, -117.37),
    ("Anaheim, CA",       33.84, -117.91),
    ("Santa Ana, CA",     33.75, -117.87),
    ("Stockton, CA",      37.96, -121.29),
    ("Irvine, CA",        33.68, -117.83),
    ("Santa Barbara, CA", 34.42, -119.70),
]

def _nearest_city(lat: float, lon: float) -> str:
    dists = [
        (name, (lat - clat) ** 2 + (lon - clon) ** 2)
        for name, clat, clon in CITIES
    ]
    return min(dists, key=lambda x: x[1])[0]


def generate(output_path: Path, limit: int) -> None:
    LOGGER.info("Fetching California Housing dataset …")
    data = fetch_california_housing(as_frame=False)

    features = data.data          # shape (20 640, 8)
    targets  = data.target        # shape (20 640,)  — MedHouseVal in $100k

    # Column indices: MedInc=0, HouseAge=1, AveRooms=2, AveBedrms=3,
    #                 Population=4, AveOccup=5, Latitude=6, Longitude=7
    rng = np.random.default_rng(42)
    idx = rng.choice(len(targets), size=min(limit, len(targets)), replace=False)

    listings = []
    for i in idx:
        lat        = float(features[i, 6])
        lon        = float(features[i, 7])
        ave_rooms  = float(features[i, 2])
        ave_bedrms = float(features[i, 3])
        price      = float(targets[i]) * 100_000

        area_sqft  = round(ave_rooms * 250, 1)
        bedrooms   = max(1.0, round(ave_bedrms))
        bathrooms  = max(1.0, round(ave_bedrms * 0.6, 1))

        listings.append({
            "location":    _nearest_city(lat, lon),
            "price":       round(price, 2),
            "area_sqft":   area_sqft,
            "bedrooms":    bedrooms,
            "bathrooms":   bathrooms,
            "source_url":  f"https://example-ca.com/listing/{i}",
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(listings, indent=2), encoding="utf-8")
    LOGGER.info("Saved %d real listings to %s", len(listings), output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate real housing data from sklearn CA dataset")
    parser.add_argument("--output", type=Path, default=Path("artifacts/raw_listings.json"))
    parser.add_argument("--limit",  type=int,  default=2000,
                        help="Number of rows to export (max 20 640)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    generate(output_path=args.output, limit=args.limit)


if __name__ == "__main__":
    main()
