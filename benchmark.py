from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from inference import FEATURE_COLUMNS, build_inputs

LOGGER = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    mode: str
    samples: int
    batch_size: int
    avg_latency_ms_per_sample: float
    throughput_samples_per_sec: float


def _make_session(onnx_model: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_model, providers=["CPUExecutionProvider"], sess_options=opts)


def _run_single_sample(session: ort.InferenceSession, df: pd.DataFrame) -> BenchmarkResult:
    t0 = time.perf_counter()
    for i in range(len(df)):
        inputs = build_inputs(df.iloc[i : i + 1])
        session.run(None, inputs)
    elapsed = time.perf_counter() - t0
    return BenchmarkResult(
        mode="single_sample",
        samples=len(df),
        batch_size=1,
        avg_latency_ms_per_sample=(elapsed / max(len(df), 1)) * 1000.0,
        throughput_samples_per_sec=len(df) / elapsed if elapsed > 0 else 0.0,
    )


def _run_batch(session: ort.InferenceSession, df: pd.DataFrame, batch_size: int) -> BenchmarkResult:
    t0 = time.perf_counter()
    for start in range(0, len(df), batch_size):
        inputs = build_inputs(df.iloc[start : start + batch_size])
        session.run(None, inputs)
    elapsed = time.perf_counter() - t0
    return BenchmarkResult(
        mode=f"batch_{batch_size}",
        samples=len(df),
        batch_size=batch_size,
        avg_latency_ms_per_sample=(elapsed / max(len(df), 1)) * 1000.0,
        throughput_samples_per_sec=len(df) / elapsed if elapsed > 0 else 0.0,
    )


def _worker_predict(args: tuple[str, pd.DataFrame]) -> int:
    onnx_model, chunk = args
    # Ensure chunk is a DataFrame (np.array_split may return ndarray on newer numpy)
    if not isinstance(chunk, pd.DataFrame):
        chunk = pd.DataFrame(chunk, columns=FEATURE_COLUMNS)
    session = _make_session(onnx_model)
    inputs = build_inputs(chunk)
    out = session.run(None, inputs)[0]
    return int(len(out))


def _run_parallel(onnx_model: str, df: pd.DataFrame, workers: int) -> BenchmarkResult:
    workers = max(1, workers)
    n = len(df)
    chunk_size = max(1, (n + workers - 1) // workers)
    splits = [
        df.iloc[i : i + chunk_size].reset_index(drop=True)
        for i in range(0, n, chunk_size)
        if len(df.iloc[i : i + chunk_size]) > 0
    ]
    t0 = time.perf_counter()
    with mp.Pool(processes=workers) as pool:
        counts = pool.map(_worker_predict, [(onnx_model, chunk) for chunk in splits])
    elapsed = time.perf_counter() - t0
    total = sum(counts)
    return BenchmarkResult(
        mode=f"parallel_{workers}p",
        samples=total,
        batch_size=max((len(c) for c in splits), default=0),
        avg_latency_ms_per_sample=(elapsed / max(total, 1)) * 1000.0,
        throughput_samples_per_sec=total / elapsed if elapsed > 0 else 0.0,
    )


def format_table(results: list[BenchmarkResult]) -> str:
    headers = ["mode", "samples", "batch_size", "latency_ms/sample", "throughput(samples/s)"]
    lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
    for item in results:
        lines.append(
            " | ".join(
                [
                    item.mode,
                    str(item.samples),
                    str(item.batch_size),
                    f"{item.avg_latency_ms_per_sample:.6f}",
                    f"{item.throughput_samples_per_sec:.2f}",
                ]
            )
        )
    return "\n".join(lines)


def run_benchmarks(
    onnx_model: Path,
    input_csv: Path,
    output_json: Path,
    limit: int,
    batch_size: int,
    workers: int,
) -> list[BenchmarkResult]:
    if not onnx_model.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_model}")
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)[FEATURE_COLUMNS]
    if limit > 0:
        df = df.head(limit)

    session = _make_session(str(onnx_model))

    results = [
        _run_single_sample(session, df),
        _run_batch(session, df, batch_size=batch_size),
        _run_parallel(str(onnx_model), df, workers=workers),
    ]

    payload = [asdict(r) for r in results]
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    LOGGER.info("Benchmark table:\n%s", format_table(results))
    LOGGER.info("Saved benchmark results to %s", output_json)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare ONNX inference performance modes")
    parser.add_argument("--onnx-model", type=Path, default=Path("artifacts/model.onnx"))
    parser.add_argument("--input-csv", type=Path, default=Path("artifacts/cleaned_listings.csv"))
    parser.add_argument("--output-json", type=Path, default=Path("artifacts/benchmark_results.json"))
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--profile", action="store_true", help="Enable cProfile")
    return parser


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
        run_benchmarks(
            onnx_model=args.onnx_model,
            input_csv=args.input_csv,
            output_json=args.output_json,
            limit=args.limit,
            batch_size=args.batch_size,
            workers=args.workers,
        )
        profiler.disable()
        profiler.dump_stats("artifacts/benchmark.profile")
        LOGGER.info("Saved profile to artifacts/benchmark.profile")
    else:
        run_benchmarks(
            onnx_model=args.onnx_model,
            input_csv=args.input_csv,
            output_json=args.output_json,
            limit=args.limit,
            batch_size=args.batch_size,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
