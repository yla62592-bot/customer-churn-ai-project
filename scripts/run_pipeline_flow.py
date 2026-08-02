"""Standalone runner for the end-to-end pipeline Flow (Analyst Crew -> Scientist Crew).

Usage:
    .venv/bin/python scripts/run_pipeline_flow.py              # real run (requires OPENAI_API_KEY, makes paid LLM calls)
    .venv/bin/python scripts/run_pipeline_flow.py --dry-run     # validates the full pipeline, NO LLM calls

Exit code is 0 on success, 1 on any failure (missing env var, handoff
validation failure, crew execution failure, or final validation failure).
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
logger = logging.getLogger("run_pipeline_flow")

# CrewAI's default LLM integration requires an OpenAI-compatible API key.
REQUIRED_ENV_VARS = ["OPENAI_API_KEY"]


def check_environment() -> list[str]:
    return [var for var in REQUIRED_ENV_VARS if not os.environ.get(var)]


def print_result(summary: dict) -> None:
    print("\n=== Pipeline Flow Summary ===")
    print(f"Run ID: {summary['run_id']}")
    print(f"Mode: {'dry-run' if summary['dry_run'] else 'real'}")
    print(f"Overall success: {summary['success']}")
    print(f"Final stage: {summary['current_stage']}")
    print(f"Analyst status: {summary['analyst_status']}")
    print(f"Handoff validation status: {summary['handoff_validation_status']}")
    print(f"Scientist status: {summary['scientist_status']}")
    print(f"Final validation status: {summary['final_validation_status']}")
    if not summary["success"]:
        print(f"Failed stage: {summary['failed_stage']}")
        print(f"Error message: {summary['error_message']}")
        if summary["handoff_issues"]:
            print(f"Handoff issues: {summary['handoff_issues']}")
        if summary["final_issues"]:
            print(f"Final issues: {summary['final_issues']}")

    checks = summary["dataset_checksums"]
    print("\n=== Dataset Checksum Verification ===")
    print(f"Raw dataset unchanged: {checks['raw_unchanged']}")
    print(f"Cleaned dataset unchanged: {checks['clean_unchanged']}")

    print("\n=== Summary Files ===")
    print("  artifacts/flow_run_summary.json")
    print("  artifacts/flow_run_summary.md")


def run(dry_run: bool) -> int:
    if not dry_run:
        missing = check_environment()
        if missing:
            logger.error("Missing required environment variable(s): %s", missing)
            print(
                "\nError: cannot run the pipeline Flow in real mode — missing required "
                f"environment variable(s): {', '.join(missing)}.\n"
                "Set them (e.g. `export OPENAI_API_KEY=sk-...`) or copy .env.example to .env "
                "and export its values, then try again.\n"
                "Use --dry-run to validate the full pipeline without an LLM API key."
            )
            return 1

    from flow.pipeline_flow import PipelineFlow

    logger.info("Starting PipelineFlow (dry_run=%s)", dry_run)
    pipeline_flow = PipelineFlow()
    summary = pipeline_flow.kickoff(inputs={"dry_run": dry_run})

    print_result(summary)
    return 0 if summary["success"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the end-to-end pipeline Flow.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full pipeline directly through the existing tools, without any LLM API calls.",
    )
    args = parser.parse_args()
    return run(dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
