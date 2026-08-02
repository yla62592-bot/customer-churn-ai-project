"""Standalone runner for the Data Analyst Crew.

Usage:
    .venv/bin/python scripts/run_analyst_crew.py             # real run (requires OPENAI_API_KEY, makes paid LLM calls)
    .venv/bin/python scripts/run_analyst_crew.py --dry-run    # validates orchestration & tools, NO LLM calls
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_analyst_crew")

# CrewAI's default LLM integration requires an OpenAI-compatible API key.
REQUIRED_ENV_VARS = ["OPENAI_API_KEY"]


def check_environment() -> list[str]:
    return [var for var in REQUIRED_ENV_VARS if not os.environ.get(var)]


def print_artifact_checklist() -> bool:
    from crews.analyst_crew.tools import validate_analyst_outputs_impl

    result = validate_analyst_outputs_impl()
    print("\n=== Final Artifact Checklist ===")
    for path in result["artifacts_verified"]:
        print(f"  [OK]      {path}")
    for path in result["artifacts_missing"]:
        print(f"  [MISSING] {path}")
    print(f"\n{result['message']}")
    return result["success"]


def run_dry_run() -> int:
    """Validates crew orchestration (agent/task/crew wiring) and executes the
    underlying tool functions directly, in the required sequential order,
    WITHOUT calling any LLM or making any API request."""
    from crews.analyst_crew.crew import build_analyst_crew
    from crews.analyst_crew.tools import (
        clean_dataset_impl,
        create_dataset_contract_impl,
        inspect_dataset_impl,
        run_eda_impl,
        validate_cleaned_dataset_against_contract_impl,
    )

    logger.info("DRY RUN: building crew object to validate orchestration (no LLM calls)")
    crew = build_analyst_crew()
    logger.info(
        "DRY RUN: crew built OK - agents=%d tasks=%d process=%s",
        len(crew.agents),
        len(crew.tasks),
        crew.process,
    )
    print(f"\n=== DRY RUN: Crew Orchestration Validated ===")
    print(f"Agents: {[a.role for a in crew.agents]}")
    print(f"Tasks: {len(crew.tasks)} (sequential process)")

    steps = [
        ("Inspect raw dataset", inspect_dataset_impl),
        ("Clean dataset", clean_dataset_impl),
        ("Create dataset contract", create_dataset_contract_impl),
        ("Validate cleaned dataset against contract", validate_cleaned_dataset_against_contract_impl),
        ("Run EDA", run_eda_impl),
    ]

    print("\n=== DRY RUN: Executing Pipeline Tools Directly (no LLM calls) ===")
    all_ok = True
    for label, fn in steps:
        print(f"\n-> {label}")
        result = fn()
        status = "OK" if result["success"] else "FAILED"
        print(f"   [{status}] {result['message']}")
        if not result["success"]:
            all_ok = False
            logger.error("DRY RUN step failed: %s", label)
            break

    checklist_ok = print_artifact_checklist()
    overall_ok = all_ok and checklist_ok
    print(f"\nDRY RUN {'PASSED' if overall_ok else 'FAILED'}")
    return 0 if overall_ok else 1


def run_real() -> int:
    missing = check_environment()
    if missing:
        logger.error("Missing required environment variable(s): %s", missing)
        print(
            "\nError: cannot run the Data Analyst Crew — missing required environment "
            f"variable(s): {', '.join(missing)}.\n"
            "Set them (e.g. `export OPENAI_API_KEY=sk-...`) or copy .env.example to .env "
            "and export its values, then try again.\n"
            "Use --dry-run to validate crew orchestration and tools without an LLM API key."
        )
        return 1

    from crews.analyst_crew.crew import build_analyst_crew

    logger.info("Building Data Analyst Crew for a real run")
    crew = build_analyst_crew()
    logger.warning("Kicking off crew now — this WILL make real, billed LLM API calls.")
    crew.kickoff()

    checklist_ok = print_artifact_checklist()
    return 0 if checklist_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Data Analyst Crew.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate crew orchestration and run pipeline tools directly, without any LLM API calls.",
    )
    args = parser.parse_args()

    if args.dry_run:
        logger.info("Starting Data Analyst Crew runner in DRY-RUN mode")
        return run_dry_run()

    logger.info("Starting Data Analyst Crew runner in REAL mode")
    return run_real()


if __name__ == "__main__":
    raise SystemExit(main())
