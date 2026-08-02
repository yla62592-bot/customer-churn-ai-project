"""Telco Customer Churn AI — Streamlit dashboard.

Single-file, tab-based app reusing existing project artifacts (cleaned
data, trained model, metrics, EDA insights, and pipeline flow summaries).
Never retrains the model and never modifies any dataset or artifact. Does
not require an LLM API key to view the dashboard or make predictions.
"""

from __future__ import annotations

import streamlit as st

from app import components as C

st.set_page_config(
    page_title="Telco Customer Churn AI",
    page_icon="📉",
    layout="wide",
)

st.title("📉 Telco Customer Churn AI")
st.caption(
    "A decision-support dashboard for predicting customer churn risk and understanding the "
    "business insights, model performance, and pipeline health behind those predictions — "
    "built on this project's validated data pipeline (CrewAI, scikit-learn)."
)

tab_overview, tab_insights, tab_prediction, tab_performance, tab_pipeline = st.tabs(
    [
        "📊 Overview",
        "💡 Business Insights",
        "🔮 Customer Churn Prediction",
        "🧪 Model Performance",
        "⚙️ AI Pipeline Status",
    ]
)

with tab_overview:
    C.render_overview_tab()

with tab_insights:
    C.render_business_insights_tab()

with tab_prediction:
    C.render_prediction_tab()

with tab_performance:
    C.render_model_performance_tab()

with tab_pipeline:
    C.render_pipeline_status_tab()
