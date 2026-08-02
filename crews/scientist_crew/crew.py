"""Assembles the Data Scientist Crew: 3 agents, 5 sequential tasks.

Order: validate modeling inputs & feature requirements -> run feature
engineering & model training -> validate features.csv and prove no data
leakage -> validate model metrics and load/test the saved model -> final
validation that all required Data Scientist outputs exist.

This crew does not run EDA, does not build the CrewAI Flow, and does not
build the Streamlit app — it only trains and validates models via the
existing scripts/train_models.py pipeline.
"""

from __future__ import annotations

import logging

from crewai import Crew, Process

from crews.scientist_crew.agents import (
    build_feature_engineering_agent,
    build_model_evaluation_agent,
    build_model_training_agent,
)
from crews.scientist_crew.tasks import build_tasks

logger = logging.getLogger(__name__)


def build_scientist_crew() -> Crew:
    """Constructs the full Data Scientist Crew. Safe to call without an LLM
    API key configured — agent/task/crew construction does not call the
    LLM; only Crew.kickoff() does."""
    logger.info("Assembling Data Scientist Crew")

    feature_engineering_agent = build_feature_engineering_agent()
    model_training_agent = build_model_training_agent()
    model_evaluation_agent = build_model_evaluation_agent()

    tasks = build_tasks(
        feature_engineering_agent=feature_engineering_agent,
        model_training_agent=model_training_agent,
        model_evaluation_agent=model_evaluation_agent,
    )

    crew = Crew(
        agents=[feature_engineering_agent, model_training_agent, model_evaluation_agent],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
    )
    logger.info(
        "Data Scientist Crew assembled: %d agents, %d tasks (sequential)",
        len(crew.agents),
        len(crew.tasks),
    )
    return crew
