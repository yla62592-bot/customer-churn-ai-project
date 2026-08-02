"""CrewAI Flow coordinating the Data Analyst Crew and Data Scientist Crew.

Stage order (fixed, deterministic):
    1. initialize_pipeline
    2. execute_analyst_crew
    3. validate_handoff              (router: PROCEED / STOP)
    4a. execute_scientist_crew        (only if handoff validation passed)
    4b. handle_handoff_stop           (only if handoff validation failed)
    5. validate_final_outputs_step    (only after execute_scientist_crew)
    6. produce_summary                 (always runs, on either path)

Reuses build_analyst_crew()/build_scientist_crew() for real execution and
the existing tool "_impl" functions for dry-run execution and for both
validation stages — no cleaning/EDA/preprocessing/training/validation logic
is duplicated here.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from crewai.flow import Flow, listen, or_, router, start

from flow import config
from flow.state import PipelineState, StageRecord, StageStatus
from flow.validators import validate_analyst_to_scientist_handoff, validate_final_outputs

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PipelineFlow(Flow[PipelineState]):
    initial_state = PipelineState

    # ------------------------------------------------------------- helpers --

    def _start_stage(self, name: str) -> None:
        self.state.current_stage = name
        self.state.stage_records.append(
            StageRecord(name=name, status=StageStatus.RUNNING, started_at=_now_iso())
        )
        logger.info("Stage START: %s", name)

    def _end_stage(self, name: str, status: StageStatus, detail: str | None = None) -> None:
        for record in reversed(self.state.stage_records):
            if record.name == name and record.status == StageStatus.RUNNING:
                record.ended_at = _now_iso()
                record.status = status
                record.detail = detail
                break
        log = logger.info if status == StageStatus.SUCCESS else logger.error
        log("Stage END: %s -> %s%s", name, status.value, f" ({detail})" if detail else "")

    def _fail(self, stage: str, message: str) -> None:
        self.state.error_message = message
        self.state.failed_stage = stage
        logger.error("Pipeline failure at stage '%s': %s", stage, message)

    # -------------------------------------------------------- pipeline stages --

    @start()
    def initialize_pipeline(self) -> None:
        self.state.run_id = self.state.id
        self.state.started_at = _now_iso()
        self._start_stage("initialize_pipeline")

        self.state.raw_checksum_before = _sha256(config.RAW_DATASET_PATH)
        self.state.clean_checksum_before = _sha256(config.CLEAN_DATA_PATH)

        logger.info(
            "Pipeline initialized: run_id=%s dry_run=%s raw_checksum=%s clean_checksum=%s",
            self.state.run_id,
            self.state.dry_run,
            self.state.raw_checksum_before,
            self.state.clean_checksum_before,
        )
        self._end_stage("initialize_pipeline", StageStatus.SUCCESS)

    @listen(initialize_pipeline)
    def execute_analyst_crew(self) -> None:
        self._start_stage("execute_analyst_crew")
        self.state.analyst_status = StageStatus.RUNNING
        try:
            if self.state.dry_run:
                result = self._run_analyst_dry_run()
            else:
                result = self._run_analyst_real()
        except Exception as exc:  # noqa: BLE001 - must degrade gracefully, never crash the flow
            message = f"Analyst crew execution raised an unexpected error: {exc}"
            self.state.analyst_status = StageStatus.FAILED
            self._fail("execute_analyst_crew", message)
            self._end_stage("execute_analyst_crew", StageStatus.FAILED, message)
            return

        if result["success"]:
            self.state.analyst_status = StageStatus.SUCCESS
            self._end_stage("execute_analyst_crew", StageStatus.SUCCESS)
        else:
            self.state.analyst_status = StageStatus.FAILED
            self._fail("execute_analyst_crew", result["message"])
            self._end_stage("execute_analyst_crew", StageStatus.FAILED, result["message"])

    def _run_analyst_dry_run(self) -> dict:
        """Runs the analyst pipeline tools directly, in the same order as
        scripts/run_analyst_crew.py --dry-run. No LLM calls."""
        from crews.analyst_crew.tools import (
            clean_dataset_impl,
            create_dataset_contract_impl,
            inspect_dataset_impl,
            run_eda_impl,
            validate_cleaned_dataset_against_contract_impl,
        )

        steps = [
            ("inspect_dataset", inspect_dataset_impl),
            ("clean_dataset", clean_dataset_impl),
            ("create_dataset_contract", create_dataset_contract_impl),
            ("validate_cleaned_dataset_against_contract", validate_cleaned_dataset_against_contract_impl),
            ("run_eda", run_eda_impl),
        ]
        for label, fn in steps:
            result = fn()
            logger.info("Analyst dry-run step '%s': success=%s", label, result["success"])
            if not result["success"]:
                return {"success": False, "message": f"{label} failed: {result['message']}"}
        return {"success": True, "message": "Analyst dry-run steps completed successfully."}

    def _run_analyst_real(self) -> dict:
        """Runs the real Data Analyst Crew via its existing crew builder."""
        from crews.analyst_crew.crew import build_analyst_crew

        crew = build_analyst_crew()
        crew.kickoff()
        return {"success": True, "message": "Analyst crew kickoff completed."}

    @router(execute_analyst_crew)
    def validate_handoff(self) -> Literal["PROCEED", "STOP"]:
        self._start_stage("validate_handoff")
        self.state.handoff_validation_status = StageStatus.RUNNING

        # If the analyst crew itself did not succeed this run, the handoff
        # cannot be trusted even if artifacts from a PRIOR run happen to
        # still be sitting on disk — never let stale files produce a
        # misleading success.
        if self.state.analyst_status != StageStatus.SUCCESS:
            message = (
                "Skipping handoff validation: Data Analyst Crew execution did not "
                "succeed in this run."
            )
            self.state.handoff_issues = [message]
            self.state.handoff_validation_status = StageStatus.FAILED
            self._end_stage("validate_handoff", StageStatus.FAILED, message)
            return "STOP"

        try:
            result = validate_analyst_to_scientist_handoff()
        except Exception as exc:  # noqa: BLE001
            message = f"Handoff validation raised an unexpected error: {exc}"
            self.state.handoff_validation_status = StageStatus.FAILED
            self.state.handoff_issues = [message]
            self._fail("validate_handoff", message)
            self._end_stage("validate_handoff", StageStatus.FAILED, message)
            return "STOP"

        self.state.handoff_issues = result["issues"]
        self.state.artifact_paths.update(
            {name: config.rel(path) for name, path in config.REQUIRED_ANALYST_ARTIFACTS.items() if path.exists()}
        )

        if result["success"]:
            self.state.handoff_validation_status = StageStatus.SUCCESS
            self._end_stage("validate_handoff", StageStatus.SUCCESS)
            return "PROCEED"

        self.state.handoff_validation_status = StageStatus.FAILED
        self._fail("validate_handoff", result["message"])
        self._end_stage("validate_handoff", StageStatus.FAILED, result["message"])
        return "STOP"

    @listen("PROCEED")
    def execute_scientist_crew(self) -> None:
        self._start_stage("execute_scientist_crew")
        self.state.scientist_status = StageStatus.RUNNING
        try:
            if self.state.dry_run:
                result = self._run_scientist_dry_run()
            else:
                result = self._run_scientist_real()
        except Exception as exc:  # noqa: BLE001
            message = f"Scientist crew execution raised an unexpected error: {exc}"
            self.state.scientist_status = StageStatus.FAILED
            self._fail("execute_scientist_crew", message)
            self._end_stage("execute_scientist_crew", StageStatus.FAILED, message)
            return

        if result["success"]:
            self.state.scientist_status = StageStatus.SUCCESS
            self._end_stage("execute_scientist_crew", StageStatus.SUCCESS)
        else:
            self.state.scientist_status = StageStatus.FAILED
            self._fail("execute_scientist_crew", result["message"])
            self._end_stage("execute_scientist_crew", StageStatus.FAILED, result["message"])

    def _run_scientist_dry_run(self) -> dict:
        """Runs the scientist pipeline tools directly, in the same order as
        scripts/run_scientist_crew.py --dry-run. No LLM calls."""
        from crews.scientist_crew.tools import (
            run_training_pipeline_impl,
            validate_and_load_model_impl,
            validate_features_csv_impl,
            validate_model_metrics_impl,
            validate_modeling_inputs_impl,
        )

        steps = [
            ("validate_modeling_inputs", validate_modeling_inputs_impl),
            ("run_training_pipeline", run_training_pipeline_impl),
            ("validate_features_csv", validate_features_csv_impl),
            ("validate_model_metrics", validate_model_metrics_impl),
            ("validate_and_load_model", validate_and_load_model_impl),
        ]
        for label, fn in steps:
            result = fn()
            logger.info("Scientist dry-run step '%s': success=%s", label, result["success"])
            if not result["success"]:
                return {"success": False, "message": f"{label} failed: {result['message']}"}
        return {"success": True, "message": "Scientist dry-run steps completed successfully."}

    def _run_scientist_real(self) -> dict:
        """Runs the real Data Scientist Crew via its existing crew builder."""
        from crews.scientist_crew.crew import build_scientist_crew

        crew = build_scientist_crew()
        crew.kickoff()
        return {"success": True, "message": "Scientist crew kickoff completed."}

    @listen("STOP")
    def handle_handoff_stop(self) -> None:
        """Stops the pipeline before the Data Scientist Crew runs. Does not
        mark scientist/final validation as successful — they remain
        SKIPPED so the summary cannot be misleading."""
        self._start_stage("handle_handoff_stop")
        self.state.scientist_status = StageStatus.SKIPPED
        self.state.final_validation_status = StageStatus.SKIPPED
        self.state.validation_status = StageStatus.FAILED
        self.state.success = False
        logger.error(
            "Stopping pipeline before the Data Scientist Crew: handoff validation failed."
        )
        self._end_stage("handle_handoff_stop", StageStatus.SUCCESS, "Stopped after handoff failure")

    @listen(execute_scientist_crew)
    def validate_final_outputs_step(self) -> None:
        self._start_stage("validate_final_outputs")
        self.state.final_validation_status = StageStatus.RUNNING
        try:
            result = validate_final_outputs()
        except Exception as exc:  # noqa: BLE001
            message = f"Final validation raised an unexpected error: {exc}"
            self.state.final_validation_status = StageStatus.FAILED
            self.state.final_issues = [message]
            self.state.validation_status = StageStatus.FAILED
            self.state.success = False
            self._fail("validate_final_outputs", message)
            self._end_stage("validate_final_outputs", StageStatus.FAILED, message)
            return

        self.state.final_issues = result["issues"]
        self.state.artifact_paths.update(
            {name: config.rel(path) for name, path in config.REQUIRED_SCIENTIST_ARTIFACTS.items() if path.exists()}
        )

        if result["success"] and self.state.scientist_status == StageStatus.SUCCESS:
            self.state.final_validation_status = StageStatus.SUCCESS
            self.state.validation_status = StageStatus.SUCCESS
            self.state.success = True
            self._end_stage("validate_final_outputs", StageStatus.SUCCESS)
        else:
            self.state.final_validation_status = StageStatus.FAILED
            self.state.validation_status = StageStatus.FAILED
            self.state.success = False
            if not self.state.error_message:
                self._fail("validate_final_outputs", result["message"])
            self._end_stage("validate_final_outputs", StageStatus.FAILED, result["message"])

    @listen(or_(validate_final_outputs_step, handle_handoff_stop))
    def produce_summary(self) -> dict:
        self._start_stage("produce_summary")
        self.state.ended_at = _now_iso()
        self.state.raw_checksum_after = _sha256(config.RAW_DATASET_PATH)
        self.state.clean_checksum_after = _sha256(config.CLEAN_DATA_PATH)
        self.state.current_stage = "completed" if self.state.success else "failed"

        raw_unchanged = self.state.raw_checksum_before == self.state.raw_checksum_after
        clean_unchanged = self.state.clean_checksum_before == self.state.clean_checksum_after

        # End this stage's own record BEFORE serializing, so the summary
        # accurately reflects that produce_summary itself completed.
        self._end_stage("produce_summary", StageStatus.SUCCESS)

        summary = {
            "run_id": self.state.run_id,
            "dry_run": self.state.dry_run,
            "success": self.state.success,
            "current_stage": self.state.current_stage,
            "failed_stage": self.state.failed_stage,
            "error_message": self.state.error_message,
            "started_at": self.state.started_at,
            "ended_at": self.state.ended_at,
            "analyst_status": self.state.analyst_status.value,
            "scientist_status": self.state.scientist_status.value,
            "handoff_validation_status": self.state.handoff_validation_status.value,
            "final_validation_status": self.state.final_validation_status.value,
            "validation_status": self.state.validation_status.value,
            "handoff_issues": self.state.handoff_issues,
            "final_issues": self.state.final_issues,
            "artifact_paths": self.state.artifact_paths,
            "stage_records": [record.model_dump(mode="json") for record in self.state.stage_records],
            "dataset_checksums": {
                "raw_before": self.state.raw_checksum_before,
                "raw_after": self.state.raw_checksum_after,
                "raw_unchanged": raw_unchanged,
                "clean_before": self.state.clean_checksum_before,
                "clean_after": self.state.clean_checksum_after,
                "clean_unchanged": clean_unchanged,
            },
        }

        config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        config.FLOW_SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2, default=str))
        config.FLOW_SUMMARY_MD_PATH.write_text(_render_markdown_summary(summary))

        logger.info(
            "Flow completed: success=%s failed_stage=%s raw_unchanged=%s clean_unchanged=%s",
            self.state.success,
            self.state.failed_stage,
            raw_unchanged,
            clean_unchanged,
        )
        return summary


def _render_markdown_summary(summary: dict) -> str:
    lines = []
    lines.append("# Pipeline Flow Run Summary")
    lines.append("")
    status_word = "SUCCESS" if summary["success"] else "FAILED"
    lines.append(f"**Overall result: {status_word}**")
    lines.append("")
    lines.append(f"- Run ID: `{summary['run_id']}`")
    lines.append(f"- Mode: {'dry-run (no LLM calls)' if summary['dry_run'] else 'real (LLM calls made)'}")
    lines.append(f"- Started: {summary['started_at']}")
    lines.append(f"- Ended: {summary['ended_at']}")
    lines.append(f"- Final stage: {summary['current_stage']}")
    if not summary["success"]:
        lines.append(f"- Failed stage: {summary['failed_stage']}")
        lines.append(f"- Error message: {summary['error_message']}")
    lines.append("")

    lines.append("## Stage Statuses")
    lines.append("")
    lines.append("| Stage | Status |")
    lines.append("|---|---|")
    lines.append(f"| Analyst Crew | {summary['analyst_status']} |")
    lines.append(f"| Handoff Validation | {summary['handoff_validation_status']} |")
    lines.append(f"| Scientist Crew | {summary['scientist_status']} |")
    lines.append(f"| Final Validation | {summary['final_validation_status']} |")
    lines.append("")

    if summary["handoff_issues"]:
        lines.append("## Handoff Validation Issues")
        lines.append("")
        for issue in summary["handoff_issues"]:
            lines.append(f"- {issue}")
        lines.append("")

    if summary["final_issues"]:
        lines.append("## Final Validation Issues")
        lines.append("")
        for issue in summary["final_issues"]:
            lines.append(f"- {issue}")
        lines.append("")

    lines.append("## Artifacts")
    lines.append("")
    for name, path in summary["artifact_paths"].items():
        lines.append(f"- `{name}`: `{path}`")
    lines.append("")

    lines.append("## Dataset Checksums")
    lines.append("")
    checks = summary["dataset_checksums"]
    lines.append(f"- Raw dataset unchanged: **{checks['raw_unchanged']}** (`{checks['raw_before']}`)")
    lines.append(f"- Cleaned dataset unchanged: **{checks['clean_unchanged']}** (`{checks['clean_before']}`)")
    lines.append("")

    lines.append("## Stage Timeline")
    lines.append("")
    lines.append("| Stage | Status | Started | Ended | Detail |")
    lines.append("|---|---|---|---|---|")
    for record in summary["stage_records"]:
        lines.append(
            f"| {record['name']} | {record['status']} | {record['started_at']} | "
            f"{record['ended_at']} | {record.get('detail') or ''} |"
        )
    lines.append("")

    return "\n".join(lines)
