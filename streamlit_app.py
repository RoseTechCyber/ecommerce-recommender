import streamlit as st
import pandas as pd
import joblib
import json

# Page configuration
st.set_page_config(
    page_title="E-Commerce Recommendation System",
    page_icon="🛍️"
)

st.title("🛍️ E-Commerce Recommendation System")

st.write(
    "Get personalized product recommendations "
    "based on customer information."
)

# Load model and metadata
@st.cache_resource
def load_model():

    model = joblib.load(
        "models/recommender.joblib"
    )

    with open("models/metadata.json") as file:
        metadata = json.load(file)

    return model, metadata


model, metadata = load_model()

# Customer inputs
age = st.number_input(
    "Customer Age",
    min_value=18,
    max_value=120,
    value=25
)

previous_purchases = st.number_input(
    "Previous Purchases",
    min_value=0,
    value=8
)

average_spending = st.number_input(
    "Average Spending",
    min_value=0.0,
    value=15000.0
)

top_n = st.slider(
    "Number of Recommendations",
    min_value=1,
    max_value=5,
    value=3
)

# Recommendation button
if st.button("Get Recommendations"):

    features = {
        "age": age,
        "previous_purchases": previous_purchases,
        "average_spending": average_spending
    }

    expected_features = metadata["features"]

    input_data = pd.DataFrame(
        [[features[f] for f in expected_features]],
        columns=expected_features
    )

    probabilities = model.predict_proba(input_data)[0]

    product_ids = model.classes_

    ranked_indices = probabilities.argsort()[::-1]

    recommendations = []

    for index in ranked_indices[:top_n]:

        recommendations.append({
            "Product ID": str(product_ids[index]),
            "Score": round(
                float(probabilities[index]),
                4
            )
        })

    st.success("Recommendations generated!")

    st.dataframe(
        pd.DataFrame(recommendations),
        use_container_width=True
    )

    st.caption(
        f"Model version: {metadata['version']}"
    )
