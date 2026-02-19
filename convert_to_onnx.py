from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, StringTensorType

LOGGER = logging.getLogger(__name__)

FEATURE_COLUMNS = ["location", "area_sqft", "bedrooms", "bathrooms"]


def convert_model(model_path: Path, onnx_path: Path) -> None:
    if not model_path.exists():
        raise FileNotFoundError(f"Sklearn model not found: {model_path}")

    model = joblib.load(model_path)

    initial_types = [
        ("location", StringTensorType([None, 1])),
        ("area_sqft", FloatTensorType([None, 1])),
        ("bedrooms", FloatTensorType([None, 1])),
        ("bathrooms", FloatTensorType([None, 1])),
    ]

    onnx_model = convert_sklearn(model, initial_types=initial_types, target_opset=17)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(onnx_model.SerializeToString())
    LOGGER.info("Saved ONNX model to %s", onnx_path)


def _build_onnx_inputs(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "location": df[["location"]].astype(str).to_numpy(),
        "area_sqft": df[["area_sqft"]].astype(np.float32).to_numpy(),
        "bedrooms": df[["bedrooms"]].astype(np.float32).to_numpy(),
        "bathrooms": df[["bathrooms"]].astype(np.float32).to_numpy(),
    }


def validate_predictions(
    model_path: Path,
    onnx_path: Path,
    sample_csv: Path,
    validation_report: Path,
    sample_size: int,
) -> None:
    if not sample_csv.exists():
        raise FileNotFoundError(f"Sample CSV not found: {sample_csv}")

    model = joblib.load(model_path)
    df = pd.read_csv(sample_csv)
    df = df[FEATURE_COLUMNS].head(sample_size).copy()

    sklearn_preds = model.predict(df).astype(np.float32)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = _build_onnx_inputs(df)
    onnx_output = session.run(None, inputs)[0]
    onnx_preds = np.asarray(onnx_output).reshape(-1).astype(np.float32)

    max_abs_diff = float(np.max(np.abs(sklearn_preds - onnx_preds)))
    mean_abs_diff = float(np.mean(np.abs(sklearn_preds - onnx_preds)))

    report = {
        "sample_size": int(len(df)),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
    }
    validation_report.parent.mkdir(parents=True, exist_ok=True)
    validation_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    LOGGER.info(
        "Validation complete. max_abs_diff=%.6f, mean_abs_diff=%.6f",
        max_abs_diff,
        mean_abs_diff,
    )
    LOGGER.info("Saved validation report to %s", validation_report)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert sklearn model to ONNX and validate")
    parser.add_argument("--model-in", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--onnx-out", type=Path, default=Path("artifacts/model.onnx"))
    parser.add_argument("--sample-csv", type=Path, default=Path("artifacts/cleaned_listings.csv"))
    parser.add_argument("--validation-out", type=Path, default=Path("artifacts/onnx_validation.json"))
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    convert_model(model_path=args.model_in, onnx_path=args.onnx_out)
    validate_predictions(
        model_path=args.model_in,
        onnx_path=args.onnx_out,
        sample_csv=args.sample_csv,
        validation_report=args.validation_out,
        sample_size=args.sample_size,
    )


if __name__ == "__main__":
    main()
