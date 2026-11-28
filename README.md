# Bitcoin Multi-Horizon Price Prediction with Continuous Training

An MLOps project for forecasting Bitcoin (BTC) prices across multiple time horizons, built with a continuous training pipeline that adapts to data drift and performance degradation in the highly dynamic cryptocurrency market.

**Author:** Erza Hanif Pramudita Hanggara  

---

## Overview

Cryptocurrency markets trade around the clock and can shift dramatically in short periods of time. A model trained once on historical data will inevitably degrade as market conditions evolve. This project addresses that problem by building a prediction system that:

- Forecasts BTC prices at **multiple horizons** (1h, 3h, 6h, 12h, 24h) using a **single regression model**, with horizon treated as an input feature rather than requiring separate models per horizon.
- Continuously ingests new market data.
- Monitors for **data drift** and **performance degradation**.
- Automatically triggers **retraining** when needed, registering new model versions for deployment.

## Problem Domain

- **Domain:** Digital finance / cryptocurrency (Bitcoin)
- **ML Task:** Regression for time-series forecasting
- **Approach:** Multi-horizon forecasting via a single model, using horizon as an input feature

```
Market data up to time t → horizon → model → predicted price at t + horizon
```

## Data

**Source:** [CoinGecko API](https://www.coingecko.com/en/api)

Historical market data is pulled at an hourly resolution and includes:

| Field | Description |
|---|---|
| `timestamp` | Unix epoch timestamp (ms) |
| `prices` | BTC price at time *t* |
| `market_caps` | Market capitalization (price × circulating supply) |
| `total_volumes` | Total trading volume at time *t* |

Example response structure:

```json
{
  "prices": [[timestamp, price]],
  "market_caps": [[timestamp, market_cap]],
  "total_volumes": [[timestamp, volume]]
}
```
The raw response from the API is stored in JSON format in data/raw/. Each ingestion creates a new file with a timestamp in its filename so that previously raw data is not overwritten

Example:
```
data/raw/ 
├── bitcoin_data_20260925_100000.json 
├── bitcoin_data_20260925_110000.json 
└── bitcoin_data_20260925_120000.json
```

## Data Pipeline
The current data pipeline follows this flow:
```
CoinGecko API --> Data Ingestion --> Raw JSON --> Data Preprocessing
    --> Processed CSV --> Feature Engineering --> Training Dataset
```

The pipeline performs three stages:
1. **Data ingestion** using `src/ingest_data.py`
2. **Data preprocessing** using `src/preprocess.py`
3. **Feature engineering** using `src/feature_engineering.py`

From the repository root, run the complete data pipeline with:

```bash
python project/src/run_pipeline.py
```

When working from inside the `project/` directory, the equivalent command is:

```bash
python src/run_pipeline.py
```

## Data Ingestion

It uses the CoinGecko API to retrieve Bitcoin market data and stores the response as a timestamped JSON file in: ```data/raw/```

Run the ingestion script manually from the repository root with:

```bash
python project/src/ingest_data.py
```

Example output:
```
Fetching Bitcoin data from CoinGecko...
Data saved to: ../data/raw bitcoin_data_20260925_120000.json
Data ingestion completed.
```

The timestamped filename allows the script to be executed repeatedly without destructively overwriting previously collected raw data.

## Data Preprocessing
The preprocessing stage:
- Loads raw JSON files from data/raw/.
- Converts the JSON data into a tabular DataFrame.
- Converts Unix timestamps from milliseconds into - UTC datetime.
- Sorts records chronologically.
- Removes duplicate timestamps.
- Removes the currently incomplete hourly record.
- Combines the processed data with the existing - historical dataset.
- Saves the resulting dataset to: `data/processed/bitcoin_data.csv`

Run preprocessing manually with:

```bash
python project/src/preprocess.py
```

The current latest record is excluded because it is still in progress and therefore does not yet represent a complete observation. For example, if ingestion occurs at 14:14, the latest available data point is 14:14. Since this is not aligned to the full hour (00 minutes), it is removed, leaving only the data point at 14.00.

## Feature Engineering

Feature engineering reads `data/processed/bitcoin_data.csv` and creates the
training and inference datasets:

- `data/processed/bitcoin_train.csv` contains only complete rows suitable for
  supervised training.
- `data/processed/bitcoin_inference.csv` preserves rows before the final
  training-only NaN removal and can be used for future inference.

For each timestamp, the pipeline creates one row for each forecast horizon:
**1, 3, 6, 12, and 24 hours**. The generated features are:

- Current `price`, `market_cap`, and `total_volume`.
- Price lags at 1, 3, and 6 hours.
- One-hour price return.
- Six-hour rolling volatility.
- `horizon`, which allows one model to predict all five horizons.
- `target_price`, the price at the selected future horizon.

Run feature engineering independently with:

```bash
python project/src/feature_engineering.py
```

The feature engineering step validates that the source data has positive
prices, complete hourly timestamps, and enough observations to calculate the
24-hour targets.

## Model Training

The training script uses `data/processed/bitcoin_train.csv` and performs a
chronological 80/20 train-test split. A chronological split is used to avoid
leaking future market information into the training set.

The current training configuration evaluates the `rf_deeper`
`RandomForestRegressor` experiment:

| Experiment | Estimators | Maximum depth | Minimum samples per leaf |
|---|---:|---:|---:|
| `rf_deeper` | 200 | 15 | 2 |

The experiment is evaluated separately for the 1h, 3h, 6h, 12h, and 24h
horizons using:

- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **MAPE** (Mean Absolute Percentage Error)

The mean RMSE across available horizons is printed for each experiment. The
model with the lowest mean RMSE can be selected for deployment.

Run training from the repository root:

```bash
python project/src/train.py
```

## Experiment Tracking with MLflow

Training logs parameters, dataset split information, per-horizon metrics,
mean metrics, and the fitted model to MLflow. The experiment name is:

```text
bitcoin-multihorizon-forecasting
```

The registered model names correspond to the training experiments:
`rf_baseline`, `rf_deeper`, and `rf_regularized`. Models are stored using the
MLflow scikit-learn flavor with `skops` serialization.

### Start the MLflow Tracking Server

From the repository root, start a local MLflow server using SQLite for
metadata and `mlartifacts/` for model artifacts:

```bash
mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlartifacts
```

Open the MLflow UI at <http://localhost:5000>. In a Codespace, use the
forwarded port URL provided by VS Code.

In another terminal, point the training script to the tracking server and run
the experiments:

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
python project/src/train.py
```

`MLFLOW_TRACKING_URI` defaults to `http://localhost:5000` when it is not set.
The local `mlflow.db` database and `mlartifacts/` directory are runtime
outputs; they should not be committed to Git.

## Inference API with FastAPI

The inference service is implemented in `inference/app.py`. At startup, the
service reads the Production model URI from
`project/metadata/production_model.yaml` and loads the registered model from
MLflow. The service uses the latest timestamp in
`project/data/processed/bitcoin_inference.csv` and returns predictions for all
configured horizons (1h, 3h, 6h, 12h, and 24h).

The API exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Checks service status and whether the model has loaded |
| `POST` | `/predict` | Predicts prices for the latest available timestamp |

### Run the API Locally

Make sure the MLflow tracking server is running first. From the repository
root, install the inference dependencies and start the service:

```bash
pip install -r inference/requirements.txt
export MLFLOW_TRACKING_URI=http://localhost:5000
uvicorn inference.app:app --host 0.0.0.0 --port 8000
```

Check the service health:

```bash
curl http://localhost:8000/health
```

Request predictions:

```bash
curl -X POST http://localhost:8000/predict
```

Interactive API documentation is available at
<http://localhost:8000/docs>.

## Run MLflow, the Inference API, and Monitoring with Docker Compose

The root `docker-compose.yaml` starts the MLflow tracking server, three
replicas of the FastAPI inference service, Prometheus, and Grafana. The
services share the `bitcoin-network` network. MLflow metadata and artifacts
are persisted locally in `mlflow.db` and `mlartifacts/`, while Grafana data is
stored in the `grafana-data` volume.

From the repository root, build and start the stack:

```bash
docker compose up -d --build --scale api=3
docker compose ps
```

The services are available at:

- MLflow UI: <http://localhost:5000>
- Prometheus: <http://localhost:9090>
- Grafana: <http://localhost:3000>
- API: the host ports mapped to container port `8000` (see below)

The API reads `project/data/processed` through a read-only bind mount. Updated
processed CSV files on the host are visible to the containers without
rebuilding the API image. The model itself is loaded from MLflow at API startup;
restart the API replicas after changing the Production model version.

The API port is published without a fixed host port, so Docker assigns a host
port to each replica. Find the assigned ports with:

```bash
docker compose ps api
```

Set `HOST_PORT` to one of those ports, then check the service or request
predictions:

```bash
HOST_PORT=32768 # replace with a port shown by docker compose ps api
curl "http://localhost:${HOST_PORT}/health"
curl -X POST "http://localhost:${HOST_PORT}/predict"
curl "http://localhost:${HOST_PORT}/metrics"
```

The `/predict` endpoint accepts no request body and returns predictions for the
latest available timestamp across the configured horizons. It must be called
with `POST`; Prometheus scrapes `/metrics` and does not invoke `/predict`.

### Prometheus Scraping

Prometheus loads `monitoring/prometheus.yml`, which scrapes the API's
`/metrics` endpoint every 15 seconds and discovers API replicas through the
Compose service DNS name. Check target health at
<http://localhost:9090/targets>; the `model-api` targets should be `UP`.

Useful Prometheus queries include:

```promql
up{job="model-api"}
```

```promql
sum by (instance) (
  rate(http_requests_total{job="model-api", endpoint="/predict"}[1m])
)
```

```promql
histogram_quantile(
  0.95,
  sum by (le, instance) (
    rate(http_request_duration_seconds_bucket{job="model-api", endpoint="/predict"}[5m])
  )
)
```

Prometheus scrapes every 15 seconds to capture operational changes such as
request throughput and latency. Prediction and model-quality gauges remain
unchanged between updates; scraping does not cause a prediction or a model
evaluation.

### Grafana Dashboard

Open Grafana at <http://localhost:3000>. On first login, use the Grafana
default credentials (`admin` / `admin`) and change the password if prompted.
Add a Prometheus data source with the URL `http://prometheus:9090`, then create
a dashboard with panels such as:

| Panel | Prometheus query | Meaning |
|---|---|---|
| Prediction throughput | `sum by (instance) (rate(http_requests_total{job="model-api", endpoint="/predict"}[1m]))` | Prediction requests per second |
| Prediction p95 latency | `histogram_quantile(0.95, sum by (le, instance) (rate(http_request_duration_seconds_bucket{job="model-api", endpoint="/predict"}[5m])))` | 95th-percentile request duration |
| API process CPU | `100 * rate(process_cpu_seconds_total{job="model-api"}[1m])` | Python process CPU, expressed as percent of one CPU core |
| API process memory | `process_resident_memory_bytes{job="model-api"}` | Python process resident memory |
| Predicted price | `bitcoin_predicted_price{job="model-api"}` | Latest prediction, labeled by horizon |
| Rolling RMSE | `max by (horizon) (bitcoin_model_rmse_rolling{job="model-api"})` | Recent model error for each forecast horizon |
| Baseline RMSE | `max by (horizon) (bitcoin_model_rmse_baseline{job="model-api"})` | MLflow test-set RMSE for comparison |
| Feature PSI | `max by (feature) (bitcoin_feature_psi{job="model-api"})` | Input-feature distribution shift from the training baseline |

Set the dashboard time range to a relative range such as **Last 1 hour** and
choose an auto-refresh interval such as **15s**. A flat prediction or
evaluation line between updates is expected. CPU and memory above describe the
Python API process, not total container usage.

The API recalculates rolling model-quality metrics hourly using up to the
latest seven days of labeled evaluation data. RMSE and MAE are calculated per
horizon; evaluation requires the actual target to be available. The latest
forecast rows therefore cannot contribute to RMSE until their target horizons
have matured. PSI compares recent feature distributions with the training
baseline. Common PSI values such as 0.1 and 0.25 are heuristics, not universal
decision boundaries.

As an initial manual review rule, investigate model decay when rolling RMSE
is at least 1.2 times its corresponding MLflow baseline for three consecutive
evaluations and there are enough labeled samples. PSI can provide supporting
evidence of feature drift, but PSI alone does not establish that model accuracy
has declined. These metrics do not automatically trigger GitHub Actions.

Prometheus currently has no persistent TSDB volume configured, so its
time-series history may be lost when its container is recreated. Grafana
dashboard data is persisted in `grafana-data`.

### Scale and Load-Test API Replicas

To explicitly run three API replicas:

```bash
docker compose up -d --build --scale api=3
```

Each replica has its own dynamically assigned host port; this Compose setup
does not provide a single load-balanced host endpoint. For a scaling
demonstration, use `docker compose ps api` to find mapped ports. Send requests
to those ports and inspect throughput by `instance` in Grafana. To change the
number of replicas, replace `3` with the desired count.

Stop the services with:

```bash
docker compose down
```

## Build and Run the Docker Image

The `inference/Dockerfile` packages the FastAPI inference service, its dependencies,
the production model metadata, and the processed datasets into a Python 3.14
image. Build the image from the repository root:

```bash
docker build -f inference/Dockerfile -t bitcoin-inference:latest .
```

The container expects the MLflow tracking server to be available on port 5000.
When MLflow runs on the Docker host, start the container with
`host.docker.internal` mapped to the host gateway:

```bash
docker run --rm \
  --add-host=host.docker.internal:host-gateway \
  -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
  bitcoin-inference:latest
```

Then call the API through <http://localhost:8000/health> or
<http://localhost:8000/docs> to access swagger ui and run the api test for /predict endpoint. The image exposes port `8000` and starts
Uvicorn with `inference.app:app`.

## Data Versioning with DVC
DVC (Data Version Control) is used to track dataset versions independently of Git's regular file tracking. This allows changes to the dataset to be recorded without committing the full dataset contents directly to Git.

DVC metadata is stored in .dvc files, which reference the corresponding data objects. These metadata files can be committed to Git so that dataset versions can be associated with specific repository revisions

### Track Dataset Changes
After modifying the processed dataset, check its DVC status:

`dvc status`

To compare the current data state with a previous version:

`dvc diff`

These commands help identify whether tracked data has changed and which dataset changes are associated with a version transition.

### Store and Retrieve Versioned Data

After configuring the DVC remote, upload tracked data to remote storage:

`dvc commit --force`
`dvc push`

Retrieve the tracked data from remote storage:

`dvc pull`

### Why Data Versioning Matters

Data versioning is essential for ensuring the reproducibility of machine learning experiments. In time-series forecasting, newly ingested Bitcoin market data can change the training dataset and consequently affect model performance.

Without dataset versioning, it may be difficult to reproduce previous experiments or determine whether a change in model performance was caused by changes in the model, its configuration, or the training data.

DVC tracks dataset versions through metadata files, while Git records the corresponding metadata and code history. MinIO stores the actual versioned data objects remotely.

This separation enables the project to:

- **Reproduce experiments:** Retrieve the dataset associated with a specific Git revision.
- **Track data changes:** Identify when the training dataset changes between experiments.
- **Maintain data integrity:** Preserve previous data versions instead of relying solely on the latest processed CSV.
- **Support model comparison:** Evaluate different model versions using identifiable dataset versions and consistent experimental configurations.

For reproducible results, the dataset version, code revision, preprocessing configuration, and model parameters should be recorded together for each experiment.

## Remote Storage with MinIO

MinIO is used as the S3-compatible object storage backend for DVC and is hosted in the local environment.

Instead of storing the actual dataset objects directly in the Git repository, DVC uploads them to the configured MinIO bucket. Git tracks the corresponding DVC metadata, allowing specific dataset versions to be identified and retrieved when needed.

The data versioning workflow is:

```text
Processed Dataset
       |
       v
  DVC Tracking
       |
       +----> DVC Metadata (Git)
       |
       v
    DVC Push
       |
       v
MinIO Object Storage
```

The repository is currently configured with a DVC remote named `minio`,
using the `mlops-bitcoin/dvc` bucket path. Access credentials must be
configured locally or through environment variables and must not be committed
to the repository.

To inspect the configured DVC remotes, run:

```bash
dvc remote list
```

### Cloudflare Tunnel Configuration

This project uses a **Cloudflare Quick Tunnel** to expose the locally hosted MinIO S3 API endpoint to the development environment.

Because a Quick Tunnel generates a temporary URL, the endpoint may change whenever the tunnel is restarted. When this happens, update the DVC remote endpoint configuration to use the newly generated URL before performing remote operations such as `dvc push` or `dvc pull`.

Update the endpoint using:

```bash
dvc remote modify minio endpointurl https://<new-tunnel-url>
```

Replace `<new-tunnel-url>` with the current tunnel URL. The endpoint stored in
`.dvc/config` is a temporary Cloudflare Quick Tunnel URL and may need to be
updated when the tunnel restarts.

After updating the endpoint, verify the remote configuration and ensure that the tunnel is running before synchronizing data with MinIO.

## Running with Codespace
1. Open this repository on GitHub.  
2. Click **Code → Codespaces → Create codespace on main**.  
3. Wait for the environment to be automatically set up using `.devcontainer/devcontainer.json`.  
4. The required Python dependencies are installed automatically.
5. Run the complete data pipeline:

    ```bash
    python src/run_pipeline.py
    ```

    To run only data ingestion:
    ```bash
    python project/src/ingest_data.py
    ```

    To run only preprocessing:
    ```bash
    python project/src/preprocess.py
    ```

    To run only feature engineering:
    ```bash
    python project/src/feature_engineering.py
    ```

    To train and log the experiments to MLflow:
    ```bash
    python project/src/train.py
    ```

## DVC and MinIO Setup

This section describes how to configure DVC with MinIO as an S3-compatible remote storage backend. A tunnel is used to expose the MinIO endpoint when it is not directly accessible from the development environment.

### 1. Install DVC with S3 Support

Install DVC with its S3 storage dependencies:

```bash
pip install "dvc[s3]"
```

Verify the installation:

```bash
dvc --version
```

### 2. Prepare MinIO Object Storage

Ensure that a MinIO instance is running and accessible. Create a bucket to store DVC-managed data objects.

Record the following configuration details:

- MinIO endpoint URL
- Bucket name
- Access key
- Secret key

The endpoint must be reachable from the environment running DVC. Do not commit access credentials or other secrets to the Git repository.

### 3. Expose MinIO Through a Tunnel

If MinIO is not directly accessible from the development environment, establish a tunnel to expose its S3 API endpoint.

Configure the tunnel to forward traffic to the MinIO API port on the machine or environment where MinIO is running. Use the resulting reachable endpoint as the DVC remote endpoint.

The tunnel must remain active whenever DVC needs to communicate with MinIO. Use the actual endpoint and tunnel command from your environment; do not assume that a locally accessible MinIO address is also accessible from GitHub Codespaces.

### 4. Configure the DVC Remote

Configure the `minio` DVC remote using the MinIO endpoint and bucket:

```bash
dvc remote add -d minio s3://<bucket-name>/<path>
dvc remote modify minio endpointurl <endpoint-url>
```

Replace the placeholders with the actual bucket, optional object prefix, and reachable endpoint.

Configure the access credentials using environment variables or another supported secure credential mechanism. Avoid placing secrets directly in tracked configuration files.

Verify the remote configuration:

```bash
dvc remote list
```

### 5. Track the Dataset

From the `project/` directory, track the datasets with DVC:

```bash
cd project
dvc add data/processed/bitcoin_data.csv
dvc add data/raw/
```

This creates DVC metadata for the dataset and updates `.gitignore` so that the data file is not tracked directly by Git.

Commit the DVC metadata and relevant repository changes:

```bash
git add data/processed/bitcoin_data.csv.dvc .gitignore
git commit -m "Track processed dataset with DVC"
```

### 6. Upload Data to MinIO

Upload the tracked dataset to the configured remote:

```bash
dvc commit --force
dvc push
```

Check the remote synchronization status:

```bash
dvc status -c
```

### 7. Verify Dataset Versioning

Modify or regenerate the dataset, then check its status:

```bash
dvc status
```

After updating the DVC-tracked dataset, inspect the changes:

```bash
dvc add data/processed/bitcoin_data.csv
dvc diff
```

Commit the updated DVC metadata and upload the new data version:

```bash
git add data/processed/bitcoin_data.csv.dvc .gitignore
git commit -m "Update processed dataset version"
dvc commit --force
dvc push
```

The updated metadata records the new dataset version, while Git history allows the previous metadata to be recovered.

### 8. Restore a Previous Dataset Version

Check out the Git revision containing the desired DVC metadata:

```bash
git checkout <commit-hash>
dvc pull
```

This restores the dataset corresponding to that revision, provided the required data objects remain available in MinIO and the remote is accessible.

### Notes

- Git tracks the source code and DVC metadata; MinIO stores the remote data objects.
- DVC does not automatically upload every dataset modification. The relevant tracking and `dvc push` commands must be executed.
- Remote operations require valid credentials and an active connection to the MinIO endpoint.
- A tunnel endpoint may change between sessions, depending on the tunneling service and its configuration.

## Automated Pipelines with GitHub Actions

The repository has two GitHub Actions workflows:

- `.github/workflows/bitcoin_pipeline.yml` runs hourly or manually through
  `workflow_dispatch`. It pulls the DVC data, runs ingestion, preprocessing,
  and feature engineering, then commits updated DVC pointers and pushes the
  data to the configured remote. It uses `AWS_*` credentials first and falls
  back to `MINIO_*` credentials.
- `.github/workflows/mlops-automation.yml` runs tests on pushes and pull
  requests to `main`. A `repository_dispatch` event with type `retrain` also
  trains the model, evaluates it against the current Production model, and
  promotes the challenger when appropriate.

For DVC synchronization, configure the repository secrets
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, or the fallback
`MINIO_ACCESS_KEY` and `MINIO_SECRET_KEY`.

## Project Structure
```
workspace/
 ├── .dvc/
 │   └── config
 ├── .devcontainer/
 │   ├── devcontainer.json
 │   └── Dockerfile
 ├── .github/
 │   └── workflows/
 │       ├── bitcoin_pipeline.yml
 │       └── mlops-automation.yml
 ├── docker-compose.yaml      # MLflow, inference API, Prometheus, and Grafana
 ├── monitoring/
 │   └── prometheus.yml       # Prometheus scrape configuration
 ├── inference/
 │   ├── Dockerfile           # Docker image for the inference API
 │   ├── app.py               # FastAPI application
 │   └── requirements.txt     # Inference dependencies
 ├── mlflow.db                 # local MLflow metadata (not committed)
 ├── mlartifacts/              # local MLflow artifacts (not committed)
 └── project/
    ├── data/ (managed through DVC)
    │   ├── raw/
    │   └── processed/
    │       ├── bitcoin_data.csv
    │       ├── bitcoin_train.csv
    │       └── bitcoin_inference.csv
    ├── src/
    │   ├── ingest_data.py
    │   ├── preprocess.py
    │   ├── feature_engineering.py
    │   ├── run_pipeline.py
    │   ├── evaluate_and_promote.py
    │   ├── promote_to_production.py
    │   └── train.py
    ├── notebooks/
    ├── tests/
    ├── docs/
    ├── configs/
    └── requirements.txt
```
