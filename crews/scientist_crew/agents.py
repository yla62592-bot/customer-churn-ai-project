"""Agent definitions for the Data Scientist Crew.

Role/goal/backstory text lives in config/agents.yaml, not in this file, so
the crew's persona can be tuned without touching code. Agents never
duplicate preprocessing/training/evaluation logic themselves — each is only
given the tools (from tools.py) that call or verify the project's existing
validated training pipeline.
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml
from crewai import Agent

from crews.scientist_crew.tools import (
    run_training_pipeline_tool,
    validate_and_load_model_tool,
    validate_features_csv_tool,
    validate_model_metrics_tool,
    validate_modeling_inputs_tool,
    validate_scientist_outputs_tool,
)

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parent / "config"


def _load_agents_config() -> dict:
    with (CONFIG_DIR / "agents.yaml").open() as f:
        return yaml.safe_load(f)


def build_feature_engineering_agent(**agent_kwargs) -> Agent:
    """Validates the cleaned dataset/contract, feature requirements, and
    proves no data leakage occurred during preprocessing."""
    cfg = _load_agents_config()["feature_engineering_agent"]
    logger.info("Building Feature Engineering Agent")
    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        tools=[validate_modeling_inputs_tool, validate_features_csv_tool],
        verbose=True,
        **agent_kwargs,
    )


def build_model_training_agent(**agent_kwargs) -> Agent:
    """Runs the existing validated training pipeline with deterministic seeds."""
    cfg = _load_agents_config()["model_training_agent"]
    logger.info("Building Model Training Agent")
    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        tools=[run_training_pipeline_tool],
        verbose=True,
        **agent_kwargs,
    )


def build_model_evaluation_agent(**agent_kwargs) -> Agent:
    """Compares model metrics, confirms the chosen model is justified, and
    validates the saved model pipeline and reports."""
    cfg = _load_agents_config()["model_evaluation_agent"]
    logger.info("Building Model Evaluation Agent")
    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        tools=[validate_model_metrics_tool, validate_and_load_model_tool, validate_scientist_outputs_tool],
        verbose=True,
        **agent_kwargs,
    )
