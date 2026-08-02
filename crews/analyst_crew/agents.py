"""Agent definitions for the Data Analyst Crew.

Role/goal/backstory text lives in config/agents.yaml, not in this file, so
the crew's persona can be tuned without touching code. Agents never
duplicate cleaning/contract/EDA logic themselves — each is only given the
tools (from tools.py) that call the project's existing validated scripts.
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml
from crewai import Agent

from crews.analyst_crew.tools import (
    clean_dataset_tool,
    create_dataset_contract_tool,
    inspect_dataset_tool,
    run_eda_tool,
    validate_analyst_outputs_tool,
    validate_cleaned_dataset_against_contract_tool,
)

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parent / "config"


def _load_agents_config() -> dict:
    with (CONFIG_DIR / "agents.yaml").open() as f:
        return yaml.safe_load(f)


def build_data_quality_agent(**agent_kwargs) -> Agent:
    """Inspects and cleans the raw dataset. Never modifies the raw CSV directly."""
    cfg = _load_agents_config()["data_quality_agent"]
    logger.info("Building Data Quality Agent")
    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        tools=[inspect_dataset_tool, clean_dataset_tool],
        verbose=True,
        **agent_kwargs,
    )


def build_data_contract_agent(**agent_kwargs) -> Agent:
    """Generates and validates the dataset contract against the cleaned dataset."""
    cfg = _load_agents_config()["data_contract_agent"]
    logger.info("Building Data Contract Agent")
    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        tools=[create_dataset_contract_tool, validate_cleaned_dataset_against_contract_tool],
        verbose=True,
        **agent_kwargs,
    )


def build_business_insights_agent(**agent_kwargs) -> Agent:
    """Runs EDA and reports only values calculated from the dataset."""
    cfg = _load_agents_config()["business_insights_agent"]
    logger.info("Building Business Insights Agent")
    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        tools=[run_eda_tool, validate_analyst_outputs_tool],
        verbose=True,
        **agent_kwargs,
    )
