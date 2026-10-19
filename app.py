import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent

FEATURES = [
    "Age",
    "Income",
    "Total_Spendings",
    "NumWebPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Recency",
]


@st.cache_resource
def load_artifacts():
    """Load the model, scaler, training ranges and segment names saved by the notebook."""
    model = joblib.load(BASE_DIR / "models/kmeans_model.pkl")
    scaler = joblib.load(BASE_DIR / "models/scaler.pkl")
    ranges = joblib.load(BASE_DIR / "models/feature_ranges.pkl")
    with open(BASE_DIR / "segments.json") as f:
        segments = {int(k): tuple(v) for k, v in json.load(f).items()}
    return model, scaler, ranges, segments


def out_of_range(row, ranges):
    """Return the features whose value falls outside the training data range."""
    return [
        c
        for c in FEATURES
        if not ranges.loc["min", c] <= row[c] <= ranges.loc["max", c]
    ]


st.set_page_config(page_title="Customer Segmentation", layout="centered")
st.title("Customer Segmentation App")
st.write("Enter customer details to predict the segment.")

try:
    kmeans_model, scaler, ranges, SEGMENTS = load_artifacts()
except FileNotFoundError as e:
    st.error(
        f"Missing file: {e.filename}. Run the notebook first so it saves "
        "kmeans_model.pkl, scaler.pkl, feature_ranges.pkl and segments.json."
    )
    st.stop()

with st.form("customer_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=45)
        income = st.number_input(
            "Income", min_value=0, max_value=200000, value=50000, step=1000
        )
        total_spend = st.number_input(
            "Total spendings (sum of purchases)",
            min_value=0,
            max_value=20000,
            value=600,
        )
        recency = st.number_input(
            "Recency (days since last purchase)", min_value=0, max_value=365, value=50
        )
    with col2:
        web_purchases = st.number_input(
            "Number of web purchases", min_value=0, max_value=100, value=4
        )
        store_purchases = st.number_input(
            "Number of store purchases", min_value=0, max_value=100, value=6
        )
        web_visits = st.number_input(
            "Web visits per month", min_value=0, max_value=50, value=5
        )

    submitted = st.form_submit_button("Predict Segment")

if submitted:
    input_data = pd.DataFrame(
        [
            {
                "Age": age,
                "Income": income,
                "Total_Spendings": total_spend,
                "NumWebPurchases": web_purchases,
                "NumStorePurchases": store_purchases,
                "NumWebVisitsMonth": web_visits,
                "Recency": recency,
            }
        ]
    )[FEATURES]

    outside = out_of_range(input_data.iloc[0], ranges)
    if outside:
        st.warning(
            "These inputs are outside the range the model was trained on, "
            "so the prediction may be unreliable: " + ", ".join(outside)
        )

    cluster = int(kmeans_model.predict(scaler.transform(input_data))[0])
    name, description, action = SEGMENTS[cluster]

    st.success(f"Predicted segment: {name}")
    st.write(description)
    st.info(f"Suggested action: {action}")
