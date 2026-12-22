# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strict Pydantic v2 JSON schemas for inputs, outputs, errors, and agent responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

WorkstreamType = Literal["GKE", "VPC", "DR", "FinOps", "ALL"]
SeverityLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
ReadinessStatus = Literal["GREEN", "AMBER", "RED"]


class ToolErrorResponse(BaseModel):
    """Structured error returned to the LLM with actionable recovery guidance."""

    status: Literal["error"] = "error"
    error_code: str = Field(
        ..., description="Machine-readable error category (e.g., CUSTOMER_NOT_FOUND)."
    )
    message: str = Field(..., description="Human-readable summary of what failed.")
    recovery_instruction: str = Field(
        ...,
        description="Explicit next step telling the LLM how to recover or ask the user.",
    )
    suggested_values: list[str] = Field(
        default_factory=list,
        description="Valid alternative inputs the LLM can retry with.",
    )


class MeetingCalendarRequest(BaseModel):
    """Validated input schema for fetching upcoming customer meetings."""

    model_config = ConfigDict(extra="forbid")

    customer_name: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Synthetic customer account name (e.g., 'Acme Retail Corp').",
    )
    days_ahead: int = Field(
        default=7,
        ge=1,
        le=90,
        description="Lookahead window in days (1 to 90).",
    )
    workstream_filter: WorkstreamType = Field(
        default="ALL",
        description="Optional infrastructure workstream filter: GKE, VPC, DR, FinOps, or ALL.",
    )

    @field_validator("customer_name")
    @classmethod
    def _strip_customer_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("customer_name must not be blank.")
        return cleaned


class Attendee(BaseModel):
    """Meeting attendee metadata."""

    name: str
    role: str
    email: str


class MeetingRecord(BaseModel):
    """Structured representation of an upcoming PSO infrastructure meeting."""

    meeting_id: str
    title: str
    workstream: Literal["GKE", "VPC", "DR", "FinOps"]
    days_from_now: int
    scheduled_start_iso: str
    duration_minutes: int
    attendees: list[Attendee]
    agenda_items: list[str]
    linked_risk_ids: list[str]
    prior_context_summary: str


class PastMeetingNote(BaseModel):
    """Historical meeting notes relevant to upcoming preparation."""

    note_id: str
    meeting_topic: str
    date: str
    key_decisions: list[str]
    open_action_items: list[str]
    stakeholder_sentiment: str


class MeetingsLookupResponse(BaseModel):
    """Structured success output from fetch_upcoming_customer_meetings."""

    status: Literal["success"] = "success"
    customer_name: str
    engagement_name: str
    days_ahead: int
    workstream_filter: WorkstreamType
    meetings_count: int
    meetings: list[MeetingRecord]
    past_meeting_notes: list[PastMeetingNote]
    finops_summary: dict[str, object]


class InfraRiskRequest(BaseModel):
    """Validated input schema for querying customer infrastructure risks."""

    model_config = ConfigDict(extra="forbid")

    customer_name: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Synthetic customer account name (e.g., 'Acme Retail Corp').",
    )
    workstream: WorkstreamType = Field(
        default="ALL",
        description="Filter risks by infrastructure workstream (GKE, VPC, DR, FinOps, or ALL).",
    )
    min_severity: SeverityLevel = Field(
        default="LOW",
        description="Minimum severity threshold (LOW, MEDIUM, HIGH, CRITICAL).",
    )
    meeting_id: str | None = Field(
        default=None,
        description="Optional meeting ID (e.g., 'MTG-ACME-001') to scope migration risks.",
    )


class InfraRiskItem(BaseModel):
    """Single infrastructure or cloud migration risk record."""

    risk_id: str
    meeting_id: str
    workstream: Literal["GKE", "VPC", "DR", "FinOps"]
    severity: SeverityLevel
    title: str
    description: str
    impact: str
    mitigation_plan: str
    owner: str
    status: str
    target_resolution_date: str


class InfraRisksResponse(BaseModel):
    """Structured success output from infrastructure risk lookup tools."""

    status: Literal["success"] = "success"
    customer_name: str
    workstream_filter: WorkstreamType
    min_severity: SeverityLevel
    total_risks: int
    critical_and_high_count: int
    risks: list[InfraRiskItem]


class BriefingDispatchRequest(BaseModel):
    """Validated input schema for sending a meeting preparation briefing."""

    model_config = ConfigDict(extra="forbid")

    customer_name: str = Field(..., min_length=2, max_length=120)
    recipient_emails: list[str] = Field(
        ...,
        min_length=1,
        description="List of recipient email addresses (synthetic .example.com addresses).",
    )
    briefing_title: str = Field(..., min_length=5, max_length=200)
    briefing_markdown: str = Field(..., min_length=20)
    human_confirmed: bool = Field(
        default=False,
        description="Must be True ONLY after explicit human confirmation in the conversation.",
    )

    @field_validator("recipient_emails")
    @classmethod
    def _validate_emails(cls, emails: list[str]) -> list[str]:
        cleaned: list[str] = []
        for email in emails:
            addr = email.strip()
            if "@" not in addr or "." not in addr.split("@")[-1]:
                raise ValueError(f"Invalid email format: {addr!r}")
            cleaned.append(addr)
        return cleaned


class BriefingDispatchResponse(BaseModel):
    """Structured response for send_meeting_prep_briefing including HITL pause state."""

    status: Literal["sent", "pending_human_confirmation", "error"]
    requires_confirmation: bool = False
    dispatch_id: str | None = None
    customer_name: str
    recipients: list[str] = Field(default_factory=list)
    briefing_title: str
    preview_excerpt: str = ""
    message: str
    recovery_instruction: str | None = None


class MeetingPrepBriefingItem(BaseModel):
    """Executive briefing breakdown for one upcoming infrastructure meeting."""

    meeting_id: str = Field(..., description="Unique meeting identifier.")
    meeting_title: str = Field(..., description="Title of the upcoming meeting.")
    workstream: Literal["GKE", "VPC", "DR", "FinOps"] = Field(
        ..., description="Primary infrastructure workstream."
    )
    scheduled_time: str = Field(..., description="ISO-8601 scheduled timestamp.")
    key_objectives: list[str] = Field(
        ..., description="Primary technical and governance goals for this session."
    )
    top_risks: list[str] = Field(
        ..., description="Most urgent risks (with IDs and severities) to address."
    )
    recommended_talking_points: list[str] = Field(
        ..., description="Actionable talking points tailored for a PSO Infra Manager."
    )
    decision_asks: list[str] = Field(
        ..., description="Concrete decisions or sign-offs needed from stakeholders."
    )


class ExecutiveBriefingOutput(BaseModel):
    """Structured final output schema for the executive_briefing_writer_agent."""

    customer_name: str = Field(..., description="Fictional customer account name.")
    prepared_for_role: str = Field(
        default="PSO Infrastructure Manager",
        description="Target executive persona.",
    )
    overall_readiness_status: ReadinessStatus = Field(
        ..., description="Overall migration readiness traffic light (GREEN, AMBER, RED)."
    )
    executive_summary: str = Field(
        ...,
        description="Concise 3-5 sentence executive summary covering upcoming meetings and top blockers.",
    )
    meetings: list[MeetingPrepBriefingItem] = Field(
        ..., description="Structured preparation cards for each upcoming meeting."
    )
    cross_cutting_risks: list[str] = Field(
        ..., description="High-priority risks spanning multiple infrastructure workstreams."
    )
    finops_highlights: list[str] = Field(
        ..., description="Key cloud cost optimization levers and budget variance items."
    )
    recommended_next_actions: list[str] = Field(
        ..., description="Prioritized immediate actions for the PSO Infra Manager."
    )
    requires_human_approval_to_send: bool = Field(
        default=True,
        description="Always True — briefing must never be emailed without explicit human approval.",
    )
