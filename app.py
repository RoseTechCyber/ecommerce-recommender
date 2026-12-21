import os
import json
import time
import logging

from pathlib import Path

import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

from pydantic import BaseModel, Field, ConfigDict

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST
)


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

app = FastAPI(
    title="E-Commerce Recommendation API",
    version="1.0.0"
)

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("recommendation-api")


# ==========================================
# 2. PROMETHEUS METRICS
# ==========================================

RECOMMENDATION_REQUESTS = Counter(
    "recommendation_requests_total",
    "Total recommendation requests"
)

RECOMMENDATION_SUCCESS = Counter(
    "recommendation_success_total",
    "Total successful recommendation requests"
)

RECOMMENDATION_ERRORS = Counter(
    "recommendation_errors_total",
    "Total recommendation processing errors"
)

RECOMMENDATION_LATENCY = Histogram(
    "recommendation_latency_seconds",
    "Recommendation processing latency in seconds",
    buckets=(
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.5,
        5.0
    )
)

MODEL_HEALTH = Gauge(
    "recommendation_model_health",
    "Recommendation model availability"
)

MODEL_INFO = Gauge(
    "model_info",
    "Active recommendation model",
    ["version"]
)


# ==========================================
# 3. LOAD MODEL AND METADATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(BASE_DIR / "models" / "recommender.joblib")
    )
)

METADATA_PATH = BASE_DIR / "models" / "metadata.json"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if MODEL_PATH.stat().st_size == 0:
    raise RuntimeError(
        "Model file is empty"
    )

model = joblib.load(MODEL_PATH)

with open(
    METADATA_PATH,
    "r",
    encoding="utf-8"
) as file:
    metadata = json.load(file)


# ==========================================
# 4. VALIDATE MODEL SCHEMA
# ==========================================

expected_api_features = [
    "age",
    "previous_purchases",
    "average_spending"
]

metadata_features = metadata["features"]

if metadata_features != expected_api_features:
    raise RuntimeError(
        "API feature schema does not match metadata"
    )

if hasattr(model, "feature_names_in_"):

    trained_features = model.feature_names_in_.tolist()

    if trained_features != metadata_features:
        raise RuntimeError(
            "Trained model features do not match metadata"
        )

elif model.n_features_in_ != len(metadata_features):

    raise RuntimeError(
        "Model feature count does not match metadata"
    )

logger.info("Model schema validation successful")


# ==========================================
# 5. REGISTER ACTIVE MODEL
# ==========================================

MODEL_HEALTH.set(1)

MODEL_INFO.labels(
    version=metadata["version"]
).set(1)

logger.info(
    "Model version %s loaded successfully",
    metadata["version"]
)


# ==========================================
# 6. REQUEST MODELS
# ==========================================

class CustomerFeatures(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    age: int = Field(
        ...,
        ge=18,
        le=120,
        examples=[25]
    )

    previous_purchases: int = Field(
        ...,
        ge=0,
        examples=[8]
    )

    average_spending: float = Field(
        ...,
        ge=0,
        examples=[15000.0]
    )


class RecommendationRequest(BaseModel):

    features: CustomerFeatures

    top_n: int = Field(
        default=5,
        ge=1,
        le=20
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "features": {
                        "age": 25,
                        "previous_purchases": 8,
                        "average_spending": 15000.0
                    },
                    "top_n": 5
                }
            ]
        }
    )


# ==========================================
# 7. HEALTH ENDPOINT
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_version": metadata["version"],
        "service": "ecommerce-recommender"
    }


# ==========================================
# 8. RECOMMENDATION ENDPOINT
# ==========================================

@app.post("/recommend")
def recommend(request: RecommendationRequest):

    RECOMMENDATION_REQUESTS.inc()

    start_time = time.perf_counter()

    try:

        expected_features = metadata["features"]

        received_features = request.features.model_dump()

        if set(received_features) != set(expected_features):

            raise HTTPException(
                status_code=422,
                detail="Feature names do not match model schema"
            )

        input_data = pd.DataFrame(
            [[received_features[f] for f in expected_features]],
            columns=expected_features
        )

        probabilities = model.predict_proba(input_data)[0]

        product_ids = model.classes_

        ranked_indices = probabilities.argsort()[::-1]

        recommendations = []

        for index in ranked_indices[:request.top_n]:

            recommendations.append({
                "product_id": str(product_ids[index]),
                "score": float(probabilities[index])
            })

        RECOMMENDATION_SUCCESS.inc()

        response_time = time.perf_counter() - start_time

        logger.info(
            "Recommendation completed in %.4f seconds",
            response_time
        )

        return {
            "recommendations": recommendations,
            "model_version": metadata["version"],
            "response_time_seconds":  round(
                response_time,
                4
            )
        }

    except HTTPException:

        raise

    except Exception:

        RECOMMENDATION_ERRORS.inc()

        logger.exception(
            "Recommendation request failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Recommendation service error"
        )

    finally:

        RECOMMENDATION_LATENCY.observe(
            time.perf_counter() - start_time
        )


# ==========================================
# 9. PROMETHEUS METRICS ENDPOINT
# ==========================================

@app.get("/metrics", include_in_schema=False)
def metrics():

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
