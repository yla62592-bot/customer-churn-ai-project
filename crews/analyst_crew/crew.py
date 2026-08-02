"""Assembles the Data Analyst Crew: 3 agents, 4 sequential tasks.

Order: inspect + clean data -> create & validate the dataset contract ->
run EDA and produce insights -> final validation that all required analyst
outputs exist. Agents only train nothing, only run existing validated
scripts through their tools; no model training happens in this crew.
"""

from __future__ import annotations

import logging

from crewai import Crew, Process

from crews.analyst_crew.agents import (
    build_business_insights_agent,
    build_data_contract_agent,
    build_data_quality_agent,
)
from crews.analyst_crew.tasks import build_tasks

logger = logging.getLogger(__name__)


def build_analyst_crew() -> Crew:
    """Constructs the full Data Analyst Crew. Safe to call without an LLM API
    key configured — agent/task/crew construction does not call the LLM;
    only Crew.kickoff() does."""
    logger.info("Assembling Data Analyst Crew")

    data_quality_agent = build_data_quality_agent()
    data_contract_agent = build_data_contract_agent()
    business_insights_agent = build_business_insights_agent()

    tasks = build_tasks(
        data_quality_agent=data_quality_agent,
        data_contract_agent=data_contract_agent,
        business_insights_agent=business_insights_agent,
    )

    crew = Crew(
        agents=[data_quality_agent, data_contract_agent, business_insights_agent],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
    )
    logger.info(
        "Data Analyst Crew assembled: %d agents, %d tasks (sequential)",
        len(crew.agents),
        len(crew.tasks),
    )
    return crew
