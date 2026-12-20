from prometheus_client import (Counter, Histogram, Gauge, make_asgi_app)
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


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_version": metadata["version"]
        "service": "ecommerce-recommender"
    }


@app.post("/recommend")
def recommend(request: RecommendationRequest):

    start_time = time.perf_counter()

    try:

        # Get expected features from metadata
        expected_features = metadata["features"]

        # Convert Pydantic model into dictionary
        received_features = request.features.model_dump()

        # Validate feature schema
        if set(received_features.keys()) != set(expected_features):

            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Feature schema mismatch",
                    "expected": expected_features,
                    "received": list(received_features.keys())
                }
            )

        # Construct DataFrame in correct order
        input_data = pd.DataFrame(
            [[received_features[f] for f in expected_features]],
            columns=expected_features
        )

        # Generate prediction probabilities
        probabilities = model.predict_proba(input_data)[0]

        # Retrieve product classes
        product_ids = model.classes_

        # Rank highest probabilities first
        ranked_indices = probabilities.argsort()[::-1]

        recommendations = []

        for index in ranked_indices[:request.top_n]:

            recommendations.append({
                "product_id": str(product_ids[index]),
                "score": float(probabilities[index])
            })

        response_time = time.perf_counter() - start_time

        logger.info(
            "Recommendation completed in %.4f seconds",
            response_time
        )

        return {
            "recommendations": recommendations,
            "model_version": metadata["version"],
            "response_time_seconds": round(response_time, 4)
        }

    except HTTPException:
        raise

    except Exception:

        logger.exception("Recommendation request failed")

        raise HTTPException(
            status_code=500,
            detail="Recommendation service error"
        )
