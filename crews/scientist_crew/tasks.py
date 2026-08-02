"""Task definitions for the Data Scientist Crew.

Task descriptions/expected outputs live in config/tasks.yaml, not in this
file. Tasks are built and returned in the exact required sequential order:

    1. validate modeling inputs and feature requirements
    2. run feature engineering and model training
    3. validate features.csv and prove no data leakage
    4. validate model metrics and load/test the saved model
    5. final validation that all required Data Scientist outputs exist
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml
from crewai import Agent, Task

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parent / "config"


def _load_tasks_config() -> dict:
    with (CONFIG_DIR / "tasks.yaml").open() as f:
        return yaml.safe_load(f)


def build_tasks(
    feature_engineering_agent: Agent,
    model_training_agent: Agent,
    model_evaluation_agent: Agent,
) -> list[Task]:
    cfg = _load_tasks_config()
    logger.info("Building Data Scientist Crew tasks in sequential order")

    validate_modeling_inputs_task = Task(
        description=cfg["validate_modeling_inputs_task"]["description"],
        expected_output=cfg["validate_modeling_inputs_task"]["expected_output"],
        agent=feature_engineering_agent,
    )

    run_training_pipeline_task = Task(
        description=cfg["run_training_pipeline_task"]["description"],
        expected_output=cfg["run_training_pipeline_task"]["expected_output"],
        agent=model_training_agent,
        context=[validate_modeling_inputs_task],
    )

    validate_features_and_prevent_leakage_task = Task(
        description=cfg["validate_features_and_prevent_leakage_task"]["description"],
        expected_output=cfg["validate_features_and_prevent_leakage_task"]["expected_output"],
        agent=feature_engineering_agent,
        context=[run_training_pipeline_task],
    )

    validate_metrics_and_model_task = Task(
        description=cfg["validate_metrics_and_model_task"]["description"],
        expected_output=cfg["validate_metrics_and_model_task"]["expected_output"],
        agent=model_evaluation_agent,
        context=[validate_features_and_prevent_leakage_task],
    )

    final_scientist_validation_task = Task(
        description=cfg["final_scientist_validation_task"]["description"],
        expected_output=cfg["final_scientist_validation_task"]["expected_output"],
        agent=model_evaluation_agent,
        context=[validate_metrics_and_model_task],
    )

    tasks = [
        validate_modeling_inputs_task,
        run_training_pipeline_task,
        validate_features_and_prevent_leakage_task,
        validate_metrics_and_model_task,
        final_scientist_validation_task,
    ]
    logger.info("Built %d tasks", len(tasks))
    return tasks
