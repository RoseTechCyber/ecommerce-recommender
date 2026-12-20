import pandas as pd
import joblib
import json
import os
import hashlib

from datetime import datetime, timezone

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Create model directory
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset.csv")

# Features and target
X = df.drop(columns=["target"])
y = df["target"]

# This implementation expects numeric features.
if not all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes):
    raise ValueError(
        "Non-numeric features require categorical encoding."
    )

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create preprocessing and prediction pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(
        n_neighbors=5,
        weights="distance"
    ))
])

# Train model
pipeline.fit(X_train, y_train)

# Evaluate
predictions = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy:.4f}")

# Generate version
version = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S"
)

# Save model artifact
model_path = f"models/recommender.joblib"

joblib.dump(pipeline, model_path)

# Dataset fingerprint
with open("dataset.csv", "rb") as file:
    dataset_hash = hashlib.sha256(file.read()).hexdigest()

# Save model metadata
metadata = {
    "version": version,
    "accuracy": accuracy,
    "features": X.columns.tolist(),
    "dataset_sha256": dataset_hash,
    "trained_at": datetime.now(
        timezone.utc
    ).isoformat()
}

with open("models/metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

print("Model trained and saved successfully.")