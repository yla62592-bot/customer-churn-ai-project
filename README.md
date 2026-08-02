# Customer Churn AI Project

Final course project that predicts customer churn using **CrewAI**, **Python**, **Scikit-Learn**, and **Streamlit**.

## Overview

This project is in the early scaffolding stage. The goal is to build a system that:

- Analyzes customer data to identify patterns associated with churn.
- Uses **Scikit-Learn** to train and evaluate a churn prediction model.
- Coordinates multi-agent workflows (data analysis, modeling) with **CrewAI**.
- Exposes an interactive **Streamlit** app for exploring predictions.

## Project Structure

```
customer-churn-ai-project/
├── data/
│   ├── raw/          # Original, unmodified datasets
│   └── processed/    # Cleaned/feature-engineered datasets
├── artifacts/         # Saved models, encoders, and other build outputs
├── crews/
│   ├── analyst_crew/  # CrewAI agents/tasks for data analysis
│   └── scientist_crew/ # CrewAI agents/tasks for modeling
├── flow/               # Orchestration/workflow logic
├── app/                 # Streamlit application
├── tests/               # Unit and integration tests
├── notebooks/           # Exploratory analysis notebooks
├── main.py
├── requirements.txt
├── .env.example
└── README.md
```

## Status

Initial scaffolding only — no functionality implemented yet.
