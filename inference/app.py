import os
from pathlib import Path
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
import yaml
import time
import asyncio
import numpy as np

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)

PARENT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = PARENT_DIR / "project" / "metadata" / "production_model.yaml"
TRAIN_FILE = PARENT_DIR / "project" / "data" / "processed" / "bitcoin_train.csv"
INFERENCE_FILE = PARENT_DIR / "project" / "data" / "processed" / "bitcoin_inference.csv"

FEATURE_COLUMNS = [
    "price",
    "market_cap",
    "total_volume",
    "price_lag_1h",
    "price_lag_3h",
    "price_lag_6h",
    "price_return_1h",
    "volatility_6h",
    "horizon",
]

DRIFT_FEATURES = [
    "price",
    "market_cap",
    "total_volume",
    "volatility_6h",
]

EVALUATION_DAYS = 7
MIN_EVALUATION_SAMPLES = 24

model = None
model_uri = None
tracking_uri = None

def calculate_psi(reference, current, bins=10):
    reference = pd.to_numeric(
        pd.Series(reference), errors="coerce"
    ).dropna().to_numpy(dtype=float)

    current = pd.to_numeric(
        pd.Series(current), errors="coerce"
    ).dropna().to_numpy(dtype=float)

    if reference.size == 0 or current.size == 0:
        raise ValueError("PSI needs non-empty reference and current data.")

    quantiles = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if quantiles.size < 3:
        center = float(np.median(reference))
        edges = np.array([
            -np.inf,
            np.nextafter(center, -np.inf),
            np.nextafter(center, np.inf),
            np.inf,
        ])
    else:
        edges = np.concatenate(([-np.inf], quantiles[1:-1], [np.inf]))

    reference_counts = np.histogram(reference, bins=edges)[0]
    current_counts = np.histogram(current, bins=edges)[0]

    epsilon = 1e-6
    reference_pct = np.maximum(reference_counts / reference_counts.sum(), epsilon)
    current_pct = np.maximum(current_counts / current_counts.sum(), epsilon)

    return float(
        np.sum((current_pct - reference_pct) * np.log(current_pct / reference_pct))
    )


def update_quality_metrics(loaded_model, tracking_uri, model_name):
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")
    if not INFERENCE_FILE.exists():
        raise FileNotFoundError(f"Inference file not found: {INFERENCE_FILE}")

    client = MlflowClient(tracking_uri=tracking_uri)
    versions = client.get_latest_versions(
        name=model_name,
        stages=["Production"],
    )
    if not versions:
        raise RuntimeError(f"No Production version found for {model_name}.")

    production_version = versions[0]
    if not production_version.run_id:
        raise RuntimeError("Production model version has no MLflow run ID.")

    training_run = client.get_run(production_version.run_id)
    split_value = training_run.data.params.get("split_timestamp")
    if not split_value:
        raise RuntimeError("Production run has no split_timestamp parameter.")

    split_timestamp = pd.to_datetime(split_value, utc=True)

    train_df = pd.read_csv(TRAIN_FILE)
    inference_df = pd.read_csv(INFERENCE_FILE)

    for frame in (train_df, inference_df):
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"], errors="coerce", utc=True
        )
        for column in FEATURE_COLUMNS + ["target_price"]:
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")

    baseline_data = train_df[
        train_df["timestamp"] < split_timestamp
    ].dropna(subset=FEATURE_COLUMNS)

    evaluation_data = inference_df.dropna(
        subset=FEATURE_COLUMNS + ["target_price"]
    )
    evaluation_data = evaluation_data[
        evaluation_data["timestamp"] >= split_timestamp
    ].copy()

    if evaluation_data.empty:
        raise RuntimeError(
            "No labeled evaluation data exists after the model training split."
        )

    latest_eval_timestamp = evaluation_data["timestamp"].max()
    eval_cutoff = latest_eval_timestamp - pd.Timedelta(days=EVALUATION_DAYS)
    evaluation_data = evaluation_data[
        evaluation_data["timestamp"] >= eval_cutoff
    ]

    for horizon, horizon_df in evaluation_data.groupby("horizon"):
        horizon_label = str(int(horizon))
        sample_count = len(horizon_df)
        MODEL_EVALUATION_SAMPLES.labels(horizon=horizon_label).set(sample_count)

        if sample_count < MIN_EVALUATION_SAMPLES:
            print(
                f"Not enough labeled samples for {horizon_label}h evaluation: "
                f"{sample_count} < {MIN_EVALUATION_SAMPLES}"
            )
            continue

        baseline_rmse = training_run.data.metrics.get(
            f"rmse_{horizon_label}h"
        )
        if baseline_rmse is None:
            print(f"Missing MLflow baseline rmse_{horizon_label}h.")
            continue

        predictions = loaded_model.predict(horizon_df[FEATURE_COLUMNS])
        actuals = horizon_df["target_price"]

        MODEL_RMSE_ROLLING.labels(horizon=horizon_label).set(
            root_mean_squared_error(actuals, predictions)
        )
        MODEL_RMSE_BASELINE.labels(horizon=horizon_label).set(baseline_rmse)
        MODEL_MAE_ROLLING.labels(horizon=horizon_label).set(
            mean_absolute_error(actuals, predictions)
        )
        MODEL_MAPE_ROLLING.labels(horizon=horizon_label).set(
            100 * mean_absolute_percentage_error(actuals, predictions)
        )

    if baseline_data.empty:
        print("No training baseline rows available for PSI.")
        return

    recent_data = inference_df.dropna(subset=DRIFT_FEATURES).copy()
    if recent_data.empty:
        print("No current feature rows available for PSI.")
        return

    latest_timestamp = recent_data["timestamp"].max()
    recent_cutoff = latest_timestamp - pd.Timedelta(days=EVALUATION_DAYS)
    recent_data = recent_data[
        (recent_data["timestamp"] >= recent_cutoff)
        & (recent_data["timestamp"] >= split_timestamp)
    ]

    if recent_data.empty:
        print("No recent feature rows after the training split for PSI.")
        return

    for feature in DRIFT_FEATURES:
        FEATURE_PSI.labels(feature=feature).set(
            calculate_psi(baseline_data[feature], recent_data[feature])
        )

async def quality_metrics_loop(loaded_model, tracking_uri, model_name):
    while True:
        try:
            await asyncio.to_thread(
                update_quality_metrics,
                loaded_model,
                tracking_uri,
                model_name,
            )
        except (
            FileNotFoundError,
            KeyError,
            MlflowException,
            RuntimeError,
            ValueError,
        ) as exc:
            print(f"Model quality metrics refresh failed: {exc}")

        await asyncio.sleep(3600)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, model_uri, tracking_uri

    print("Loading model...")

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Configuration file not found: {CONFIG_PATH}")

    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    model_uri = config.get("model", {}).get("inference_uri")
    if not model_uri:
        raise ValueError("Model URI not specified in the configuration file.")

    tracking_uri = (
        os.getenv("MLFLOW_TRACKING_URI")
        or config.get("tracking", {}).get("tracking_uri")
        or "http://localhost:5000"
    )
    mlflow.set_tracking_uri(tracking_uri)

    try:
        model = mlflow.pyfunc.load_model(model_uri)
        print("Model loaded successfully!")
        print("Model URI:", model_uri)
        print("Signature:", model.metadata.signature)
    except Exception as e:
        raise RuntimeError(f"Failed to load the model from {model_uri}: {e}")

    quality_task = asyncio.create_task(
        quality_metrics_loop(
            model,
            tracking_uri,
            config["model"]["name"],
        )
    )

    try:
        yield
    finally:
        quality_task.cancel()
        try:
            await quality_task
        except asyncio.CancelledError:
            pass
    yield

app = FastAPI(
    title="Bitcoin Price Prediction API",
    description="Inference API backed by MLflow Registry",
    version="1.0.0",
    lifespan=lifespan,
)

REQUEST_COUNT = Counter(
    "http_requests",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
)

PREDICTED_PRICE = Gauge(
    "bitcoin_predicted_price",
    "Most recently predicted Bitcoin price by horizon",
    ["horizon"],
)

MODEL_RMSE_ROLLING = Gauge(
    "bitcoin_model_rmse_rolling",
    "Rolling RMSE of the current production model by horizon",
    ["horizon"],
)

MODEL_RMSE_BASELINE = Gauge(
    "bitcoin_model_rmse_baseline",
    "MLflow test RMSE baseline by horizon",
    ["horizon"],
)

MODEL_MAE_ROLLING = Gauge(
    "bitcoin_model_mae_rolling",
    "Rolling MAE of the current production model by horizon",
    ["horizon"],
)

MODEL_MAPE_ROLLING = Gauge(
    "bitcoin_model_mape_percent_rolling",
    "Rolling MAPE percent of the current production model by horizon",
    ["horizon"],
)

MODEL_EVALUATION_SAMPLES = Gauge(
    "bitcoin_model_evaluation_samples",
    "Number of labeled evaluation rows by horizon",
    ["horizon"],
)

FEATURE_PSI = Gauge(
    "bitcoin_feature_psi",
    "Population Stability Index for a feature",
    ["feature"],
)

@app.middleware("http")
async def observe_http_requests(request: Request, call_next):
    start_time = time.perf_counter()
    status = "500"

    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")

        if endpoint != "/metrics":
            REQUEST_COUNT.labels(
                method=request.method,
                endpoint=endpoint,
                status=status,
            ).inc()

            REQUEST_LATENCY.labels(
                method=request.method,
                endpoint=endpoint,
            ).observe(time.perf_counter() - start_time)


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_uri": model_uri,
        "tracking_uri": tracking_uri,
    }

INFERENCE_FILE = PARENT_DIR / "project" / "data" / "processed" / "bitcoin_inference.csv"

@app.post("/predict")
def predict():
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    if not INFERENCE_FILE.exists():
        raise HTTPException(status_code=404, detail=f"Inference data file not found: {INFERENCE_FILE}")

    try:
        df = pd.read_csv(INFERENCE_FILE)

        feature_columns = FEATURE_COLUMNS

        # Predict the whole dataframe at once
        # input_df = df[feature_columns]
        # predictions = model.predict(input_df)

        # Predict only the latest timestamp for each horizon
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        latest_timestamp = df["timestamp"].max()
        latest_df = df[df["timestamp"] == latest_timestamp].copy()
        latest_df = latest_df.sort_values(by="horizon")
        predictions = model.predict(latest_df[feature_columns])

        latest_df["predicted_price"] = predictions
        
        for _, row in latest_df.iterrows():
            PREDICTED_PRICE.labels(horizon=str(row["horizon"])).set(float(row["predicted_price"]))
        return {
            "model_uri": model_uri,
            "predictions": latest_df[["timestamp", "horizon", "predicted_price"]].to_dict(orient="records")
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during prediction: {e}")