from prometheus_client import (Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST)
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer
from pydantic import BaseModel, Field, ConfigDict
# from recommender import model_path, metadata

import pandas as pd
import joblib
import json
import os
import time
import logging

app = FastAPI(
    title="E-Commerce Recommendation API",
    version="1.0"
)

# -----------------------------------------
# PROMETHEUS METRICS
# -----------------------------------------

recommendation_requests = Counter(
    "recommendation_requests_total",
    "Total recommendation API requests"
)

recommendation_success = Counter(
    "recommendation_success_total",
    "Successful recommendation requests"
)

recommendation_errors = Counter(
    "recommendation_errors_total",
    "Failed recommendation processing requests"
)

recommendation_latency = Histogram(
    "recommendation_latency_seconds",
    "Recommendation processing time in seconds"
)

model_health = Gauge(
    "recommendation_model_health",
    "Recommendation model health status"
)

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("recommendation-api")

security = HTTPBearer()

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "models/recommender.joblib"
)

# Load model once
model = joblib.load(MODEL_PATH)

with open("models/metadata.json") as file:
    metadata = json.load(file)

expected_api_features = [
    "age",
    "previous_purchases",
    "average_spending"
]

MODEL_INFO.labels(
    version=metadata["version"]
).set(1)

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
        "Trained model feature count does not match metadata"
    )

print("Model schema validation successful!")



class CustomerFeatures(BaseModel):

    model_config = ConfigDict(extra="forbid")

    age: int = Field(
        ...,
        ge=18,
        le=120,
        description="Customer age",
        examples=[25]
    )

    previous_purchases: int = Field(
        ...,
        ge=0,
        description="Number of previous purchases",
        examples=[8]
    )

    average_spending: float = Field(
        ...,
        ge=0,
        description="Average customer spending",
        examples=[15000.0]
    )


class RecommendationRequest(BaseModel):

    features: CustomerFeatures

    top_n: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of recommended products"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "features": {
                    "age": 25,
                    "previous_purchases": 8,
                    "average_spending": 15000.0
                },
                "top_n": 5
            }
        }
    )
# ----------------------------------------
# PROMETHEUS MONITORING
# ----------------------------------------

RECOMMENDATION_REQUESTS = Counter(
    "recommendation_requests_total",
    "Total recommendation requests"
)

RECOMMENDATION_ERRORS = Counter(
    "recommendation_errors_total",
    "Total recommendation processing errors"
)

RECOMMENDATION_LATENCY = Histogram(
    "recommendation_latency_seconds",
    "Recommendation processing latency",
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

RECOMMENDATION_PREDICTIONS = Counter(
    "recommendation_predictions_total",
    "Successfully returned recommendation responses"
)

MODEL_INFO = Gauge(
    "model_info",
    "Active recommendation model",
    ["version"]
)

model_health.set(1)

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_version": metadata["version"]
        "service": "ecommerce-recommender"
    }


@app.post("/recommend")
def recommend(request: RecommendationRequest):

    RECOMMENDATION_REQUESTS.inc()

    start_time = time.perf_counter()

    try:

        # ---------------------------------
        # 1. Read expected features
        # ---------------------------------

        expected_features = metadata["features"]

        received_features = request.features.model_dump()

        # ---------------------------------
        # 2. Validate model schema
        # ---------------------------------

        if set(received_features) != set(expected_features):

            raise HTTPException(
                status_code=422,
                detail="Feature names do not match model schema"
            )

        # ---------------------------------
        # 3. Prepare model input
        # ---------------------------------

        input_data = pd.DataFrame(
            [[received_features[f] for f in expected_features]],
            columns=expected_features
        )

        # ---------------------------------
        # 4. Generate recommendations
        # ---------------------------------

        probabilities = model.predict_proba(input_data)[0]

        product_ids = model.classes_

        ranked_indices = probabilities.argsort()[::-1]

        recommendations = []

        for index in ranked_indices[:request.top_n]:

            recommendations.append({
                "product_id": str(product_ids[index]),
                "score": float(probabilities[index])
            })

        # ---------------------------------
        # 5. Record successful prediction
        # ---------------------------------

        RECOMMENDATION_PREDICTIONS.inc()

        response_time = time.perf_counter() - start_time

        logger.info(
            "Recommendation completed in %.4f seconds",
            response_time
        )

        return {
            "recommendations": recommendations,
            "model_version": metadata["version"],
            "response_time_seconds": round(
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

@app.get("/metrics", include_in_schema=False)
def metrics():

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
