"""Typed state for the Customer Churn pipeline Flow.

Kept fully serializable (plain str/bool/dict/list fields only) so it can be
dumped straight to JSON for artifacts/flow_run_summary.json.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class StageRecord(BaseModel):
    """A single stage's execution record, for reproducibility/auditing."""

    name: str
    status: StageStatus = StageStatus.PENDING
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    detail: Optional[str] = None


class PipelineState(BaseModel):
    """Flow state for the end-to-end Analyst -> Scientist pipeline.

    ``id`` is required by CrewAI's Flow framework itself; ``run_id`` mirrors
    it under the name this project's requirements ask for and is set once,
    at flow start, so the two are always identical for a given run.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str = ""
    dry_run: bool = False

    current_stage: str = "not_started"
    analyst_status: StageStatus = StageStatus.PENDING
    scientist_status: StageStatus = StageStatus.PENDING
    handoff_validation_status: StageStatus = StageStatus.PENDING
    final_validation_status: StageStatus = StageStatus.PENDING
    # Overall validation status across both validation stages.
    validation_status: StageStatus = StageStatus.PENDING

    error_message: Optional[str] = None
    failed_stage: Optional[str] = None

    stage_records: list[StageRecord] = Field(default_factory=list)

    # Project-root-relative artifact path strings, populated as stages complete.
    artifact_paths: dict[str, str] = Field(default_factory=dict)

    handoff_issues: list[str] = Field(default_factory=list)
    final_issues: list[str] = Field(default_factory=list)

    raw_checksum_before: Optional[str] = None
    raw_checksum_after: Optional[str] = None
    clean_checksum_before: Optional[str] = None
    clean_checksum_after: Optional[str] = None

    started_at: Optional[str] = None
    ended_at: Optional[str] = None

    success: bool = False
