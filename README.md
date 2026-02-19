# Real Estate Web Scraping -> ML Inference Pipeline

Production-style Python pipeline that scrapes public housing listings, prepares a training dataset, trains a price regressor, exports ONNX, and benchmarks inference performance.

## Project Structure

```text
real_estate_pipeline/
├── scraper.py
├── data_cleaning.py
├── train_model.py
├── convert_to_onnx.py
├── inference.py
├── benchmark.py
├── requirements.txt
└── README.md
```

## Architecture Diagram

```mermaid
flowchart LR
    A[Scraper: requests + BeautifulSoup] --> B[Raw JSON: artifacts/raw_listings.json]
    B --> C[Data Cleaning: pandas]
    C --> D[Clean CSV: artifacts/cleaned_listings.csv]
    D --> E[Training: sklearn Pipeline + RandomForest]
    E --> F[Model: artifacts/model.joblib]
    F --> G[Conversion: skl2onnx]
    G --> H[ONNX Model: artifacts/model.onnx]
    H --> I[Inference: onnxruntime]
    I --> J[Benchmark: latency + throughput]
```

## Setup

```bash
cd /Users/nishantdev/Documents/New\ project/real_estate_pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## End-to-End Run

1. Scrape listings (target >= 500):

```bash
python scraper.py --min-listings 500 --max-pages 80
```

2. Clean dataset and export CSV:

```bash
python data_cleaning.py --input artifacts/raw_listings.json --output artifacts/cleaned_listings.csv
```

3. Train model + evaluate RMSE:

```bash
python train_model.py --input artifacts/cleaned_listings.csv --model-out artifacts/model.joblib --metrics-out artifacts/metrics.json
```

4. Convert to ONNX + validate parity:

```bash
python convert_to_onnx.py --model-in artifacts/model.joblib --onnx-out artifacts/model.onnx --sample-csv artifacts/cleaned_listings.csv --validation-out artifacts/onnx_validation.json
```

5. Run inference benchmark:

```bash
python inference.py --onnx-model artifacts/model.onnx --input-csv artifacts/cleaned_listings.csv --batch-size 32 --runs 10
```

6. Compare optimized modes:

```bash
python benchmark.py --onnx-model artifacts/model.onnx --input-csv artifacts/cleaned_listings.csv --batch-size 64 --workers 4
```

## Performance Results

The pipeline writes metrics to:

- `artifacts/metrics.json` (RMSE)
- `artifacts/inference_report.json` (avg latency + throughput)
- `artifacts/benchmark_results.json` (single sample vs batch vs multiprocessing)

Example benchmark table format:

```text
mode | samples | batch_size | latency_ms/sample | throughput(samples/s)
--- | --- | --- | --- | ---
single_sample | 500 | 1 | 2.410000 | 414.94
batch_64 | 500 | 64 | 0.102000 | 9803.92
parallel_4p | 500 | 125 | 0.061000 | 16393.44
```

## Optimization Strategies Used

- Request retry + optional local page cache in scraper.
- Vectorized dtype casting and preprocessing with pandas/NumPy.
- ONNX Runtime graph optimizations (`ORT_ENABLE_ALL`).
- Batch inference to reduce per-request overhead.
- Multiprocessing benchmark mode to parallelize inference workload.
- Optional `--profile` flag (cProfile) in heavy scripts.

## Inference Pipeline Explanation

- `inference.py` loads the ONNX model with configurable thread settings.
- Input rows are converted into ONNX-compatible named tensors:
  - `location` as string tensor (`[N,1]`)
  - `area_sqft`, `bedrooms`, `bathrooms` as float32 tensors (`[N,1]`)
- Batches are executed through ONNX Runtime session.
- Latency and throughput are measured over repeated runs.

## CLI and Caching

Every module supports `--help` via `argparse`.

- Scraper caching:
  - default cache directory: `artifacts/cache`
  - disable with `--disable-cache`
- Profiling:
  - `scraper.py`, `train_model.py`, and `benchmark.py` support `--profile`

## Notes

- Default source URL template is realtor.com pagination and may change over time.
- If extraction returns fewer than 500 entries, increase pages or provide a different `--url-template` that contains listing-rich pages.
