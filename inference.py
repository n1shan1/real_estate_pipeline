from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd

LOGGER = logging.getLogger(__name__)
FEATURE_COLUMNS = ["location", "area_sqft", "bedrooms", "bathrooms"]


def load_session(onnx_path: Path, intra_threads: int, inter_threads: int) -> ort.InferenceSession:
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = intra_threads
    session_options.inter_op_num_threads = inter_threads
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
        sess_options=session_options,
    )


def build_inputs(batch_df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "location": batch_df[["location"]].astype(str).to_numpy(),
        "area_sqft": batch_df[["area_sqft"]].astype(np.float32).to_numpy(),
        "bedrooms": batch_df[["bedrooms"]].astype(np.float32).to_numpy(),
        "bathrooms": batch_df[["bathrooms"]].astype(np.float32).to_numpy(),
    }


def run_batch_inference(
    session: ort.InferenceSession,
    features: pd.DataFrame,
    batch_size: int,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for start in range(0, len(features), batch_size):
        batch = features.iloc[start : start + batch_size]
        inputs = build_inputs(batch)
        preds = session.run(None, inputs)[0]
        outputs.append(np.asarray(preds).reshape(-1))

    if not outputs:
        return np.array([], dtype=np.float32)
    return np.concatenate(outputs).astype(np.float32)


def benchmark(
    session: ort.InferenceSession,
    features: pd.DataFrame,
    batch_size: int,
    runs: int,
) -> dict[str, float]:
    if runs < 1:
        raise ValueError("runs must be >= 1")

    run_times: list[float] = []
    total_samples = 0
    for _ in range(runs):
        t0 = time.perf_counter()
        preds = run_batch_inference(session, features, batch_size=batch_size)
        elapsed = time.perf_counter() - t0
        run_times.append(elapsed)
        total_samples += len(preds)

    mean_time = float(np.mean(run_times))
    avg_latency_ms = mean_time * 1000.0 / max(len(features), 1)
    throughput = (total_samples / sum(run_times)) if sum(run_times) > 0 else 0.0

    return {
        "samples": float(len(features)),
        "batch_size": float(batch_size),
        "runs": float(runs),
        "avg_latency_ms_per_sample": avg_latency_ms,
        "throughput_samples_per_sec": float(throughput),
    }


def run(
    onnx_model: Path,
    input_csv: Path,
    output_json: Path,
    limit: int,
    batch_size: int,
    runs: int,
    intra_threads: int,
    inter_threads: int,
) -> None:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)
    features = df[FEATURE_COLUMNS].head(limit if limit > 0 else len(df)).copy()

    session = load_session(onnx_model, intra_threads=intra_threads, inter_threads=inter_threads)
    report = benchmark(session, features, batch_size=batch_size, runs=runs)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Inference benchmark saved to %s", output_json)
    LOGGER.info("Average latency per sample: %.4f ms", report["avg_latency_ms_per_sample"])
    LOGGER.info("Throughput: %.2f samples/sec", report["throughput_samples_per_sec"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ONNX inference and latency benchmark")
    parser.add_argument("--onnx-model", type=Path, default=Path("artifacts/model.onnx"))
    parser.add_argument("--input-csv", type=Path, default=Path("artifacts/cleaned_listings.csv"))
    parser.add_argument("--output-json", type=Path, default=Path("artifacts/inference_report.json"))
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--intra-threads", type=int, default=0)
    parser.add_argument("--inter-threads", type=int, default=0)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    run(
        onnx_model=args.onnx_model,
        input_csv=args.input_csv,
        output_json=args.output_json,
        limit=args.limit,
        batch_size=args.batch_size,
        runs=args.runs,
        intra_threads=args.intra_threads,
        inter_threads=args.inter_threads,
    )


if __name__ == "__main__":
    main()
