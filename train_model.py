from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LOGGER = logging.getLogger(__name__)

FEATURES = ["location", "area_sqft", "bedrooms", "bathrooms"]
TARGET = "price"


def build_pipeline(random_state: int, n_estimators: int) -> Pipeline:
    numeric_features = ["area_sqft", "bedrooms", "bathrooms"]
    categorical_features = ["location"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(missing_values=np.nan, strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def train(
    input_csv: Path,
    model_path: Path,
    metrics_path: Path,
    test_size: float,
    random_state: int,
    n_estimators: int,
) -> None:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")

    df = pd.read_csv(input_csv)
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    x = df[FEATURES]
    y = df[TARGET].astype(float)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    pipeline = build_pipeline(random_state=random_state, n_estimators=n_estimators)
    pipeline.fit(x_train, y_train)

    preds = pipeline.predict(x_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    metrics = {
        "rmse": rmse,
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "features": FEATURES,
        "target": TARGET,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info("Training complete. RMSE=%.2f", rmse)
    LOGGER.info("Saved model to %s", model_path)
    LOGGER.info("Saved metrics to %s", metrics_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train price prediction model")
    parser.add_argument("--input", type=Path, default=Path("artifacts/cleaned_listings.csv"))
    parser.add_argument("--model-out", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--metrics-out", type=Path, default=Path("artifacts/metrics.json"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--profile", action="store_true", help="Enable cProfile")
    return parser


def run(args: argparse.Namespace) -> None:
    train(
        input_csv=args.input,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
        test_size=args.test_size,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    if args.profile:
        import cProfile

        profiler = cProfile.Profile()
        profiler.enable()
        run(args)
        profiler.disable()
        profiler.dump_stats("artifacts/train_model.profile")
        LOGGER.info("Saved profile to artifacts/train_model.profile")
    else:
        run(args)


if __name__ == "__main__":
    main()
