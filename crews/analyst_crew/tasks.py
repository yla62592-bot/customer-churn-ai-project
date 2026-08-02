"""Task definitions for the Data Analyst Crew.

Task descriptions/expected outputs live in config/tasks.yaml, not in this
file. Tasks are built and returned in the exact required sequential order:

    1. inspect and clean data
    2. create and validate the dataset contract
    3. run EDA and produce insights
    4. final validation that all required analyst outputs exist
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
    data_quality_agent: Agent,
    data_contract_agent: Agent,
    business_insights_agent: Agent,
) -> list[Task]:
    cfg = _load_tasks_config()
    logger.info("Building Data Analyst Crew tasks in sequential order")

    inspect_and_clean_task = Task(
        description=cfg["inspect_and_clean_task"]["description"],
        expected_output=cfg["inspect_and_clean_task"]["expected_output"],
        agent=data_quality_agent,
    )

    create_and_validate_contract_task = Task(
        description=cfg["create_and_validate_contract_task"]["description"],
        expected_output=cfg["create_and_validate_contract_task"]["expected_output"],
        agent=data_contract_agent,
        context=[inspect_and_clean_task],
    )

    run_eda_task = Task(
        description=cfg["run_eda_task"]["description"],
        expected_output=cfg["run_eda_task"]["expected_output"],
        agent=business_insights_agent,
        context=[create_and_validate_contract_task],
    )

    final_validation_task = Task(
        description=cfg["final_validation_task"]["description"],
        expected_output=cfg["final_validation_task"]["expected_output"],
        agent=business_insights_agent,
        context=[run_eda_task],
    )

    tasks = [
        inspect_and_clean_task,
        create_and_validate_contract_task,
        run_eda_task,
        final_validation_task,
    ]
    logger.info("Built %d tasks", len(tasks))
    return tasks
