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

"""Infrastructure migration risk analysis tools with guided error handling."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from app.schemas import (
    InfraRiskItem,
    InfraRiskRequest,
    InfraRisksResponse,
    ToolErrorResponse,
)
from app.tools.calendar_tools import (
    VALID_WORKSTREAMS,
    _load_synthetic_dataset,
    _match_customer_key,
)

SEVERITY_ORDER = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
VALID_SEVERITIES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def _normalize_workstream(value: str) -> str:
    cleaned = value.strip() if isinstance(value, str) else "ALL"
    upper = cleaned.upper()
    if upper == "ALL":
        return "ALL"
    if upper == "FINOPS":
        return "FinOps"
    if upper in {"GKE", "VPC", "DR"}:
        return upper
    return cleaned


def fetch_customer_infra_risks(
    customer_name: str,
    workstream: str = "ALL",
    min_severity: str = "LOW",
) -> dict[str, Any]:
    """Fetch open cloud infrastructure risks for a synthetic PSO customer account.

    Retrieves active technical, security, networking, disaster recovery, and FinOps
    risks from the synthetic engagement register, filtered by workstream and minimum
    severity level, sorted from CRITICAL down to LOW.

    Args:
        customer_name: Fictional customer account name (e.g., ``"Acme Retail Corp"``).
        workstream: Infrastructure domain filter: ``"GKE"``, ``"VPC"``, ``"DR"``,
            ``"FinOps"``, or ``"ALL"``. Defaults to ``"ALL"``.
        min_severity: Minimum risk severity to include: ``"LOW"``, ``"MEDIUM"``,
            ``"HIGH"``, or ``"CRITICAL"``. Defaults to ``"LOW"``.

    Returns:
        A dictionary matching :class:`app.schemas.InfraRisksResponse` when matching
        risks are found, or :class:`app.schemas.ToolErrorResponse` containing an
        actionable ``recovery_instruction`` when parameters are invalid or no match
        exists.
    """
    return retrieve_infra_migration_risks(
        customer_name=customer_name,
        workstream=workstream,
        min_severity=min_severity,
        meeting_id=None,
    )


def retrieve_infra_migration_risks(
    customer_name: str,
    workstream: str = "ALL",
    min_severity: str = "LOW",
    meeting_id: str | None = None,
) -> dict[str, Any]:
    """Retrieve infrastructure migration risks scoped by workstream, severity, or meeting ID.

    Correlates open migration blockers (GKE Workload Identity, Shared VPC BGP
    failover, multi-region DR RTO/RPO, and FinOps dual-run spend) directly to
    upcoming customer meetings so the PSO Infrastructure Manager can prioritize
    mitigation owners and sign-off gates.

    Args:
        customer_name: Fictional customer account name (e.g., ``"Acme Retail Corp"``).
        workstream: Optional domain filter: ``"GKE"``, ``"VPC"``, ``"DR"``,
            ``"FinOps"``, or ``"ALL"``. Defaults to ``"ALL"``.
        min_severity: Minimum severity threshold: ``"LOW"``, ``"MEDIUM"``,
            ``"HIGH"``, or ``"CRITICAL"``. Defaults to ``"LOW"``.
        meeting_id: Optional meeting identifier (e.g., ``"MTG-ACME-001"``) to return
            only risks linked to that specific meeting.

    Returns:
        A dictionary conforming to :class:`app.schemas.InfraRisksResponse` on success,
        or :class:`app.schemas.ToolErrorResponse` with ``recovery_instruction`` on
        invalid inputs, unknown customer, or unmatched filters.
    """
    try:
        normalized_ws = _normalize_workstream(workstream)
        normalized_sev = min_severity.strip().upper() if isinstance(min_severity, str) else "LOW"
        cleaned_meeting_id = meeting_id.strip() if isinstance(meeting_id, str) and meeting_id.strip() else None

        request = InfraRiskRequest(
            customer_name=customer_name,
            workstream=normalized_ws,  # type: ignore[arg-type]
            min_severity=normalized_sev,  # type: ignore[arg-type]
            meeting_id=cleaned_meeting_id,
        )
    except ValidationError as exc:
        return ToolErrorResponse(
            error_code="INVALID_RISK_QUERY",
            message=f"Invalid infrastructure risk query: {exc.errors()[0]['msg']}",
            recovery_instruction=(
                "Retry with a valid customer_name (e.g., 'Acme Retail Corp'), "
                "workstream in ['GKE', 'VPC', 'DR', 'FinOps', 'ALL'], and "
                "min_severity in ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']."
            ),
            suggested_values=VALID_WORKSTREAMS + VALID_SEVERITIES,
        ).model_dump()

    try:
        dataset = _load_synthetic_dataset()
    except (OSError, json.JSONDecodeError) as exc:
        return ToolErrorResponse(
            error_code="DATASET_UNAVAILABLE",
            message=f"Could not read synthetic risk dataset: {exc}",
            recovery_instruction=(
                "Report that the local synthetic dataset is unreadable and do not "
                "fabricate infrastructure risk items."
            ),
        ).model_dump()

    customers = dataset.get("customers", {})
    matched_key = _match_customer_key(customers, request.customer_name)
    if not matched_key:
        available = sorted(customers.keys())
        return ToolErrorResponse(
            error_code="CUSTOMER_NOT_FOUND",
            message=f"No synthetic customer found matching '{request.customer_name}'.",
            recovery_instruction=(
                f"Do not invent risks. Call retrieve_infra_migration_risks with an "
                f"available synthetic customer ({', '.join(available)}) or ask the user."
            ),
            suggested_values=available,
        ).model_dump()

    customer_data = customers[matched_key]
    raw_risks = customer_data.get("infra_risks", [])
    min_rank = SEVERITY_ORDER[request.min_severity]

    # Also allow matching via meeting.linked_risk_ids when meeting_id is specified
    linked_ids: set[str] = set()
    if request.meeting_id:
        for meeting in customer_data.get("upcoming_meetings", []):
            if meeting.get("meeting_id", "").upper() == request.meeting_id.upper():
                linked_ids.update(meeting.get("linked_risk_ids", []))

    matched_risks: list[InfraRiskItem] = []
    for raw in raw_risks:
        item = InfraRiskItem(**raw)
        if SEVERITY_ORDER[item.severity] < min_rank:
            continue
        if request.workstream != "ALL" and item.workstream != request.workstream:
            continue
        if request.meeting_id:
            if (
                item.meeting_id.upper() != request.meeting_id.upper()
                and item.risk_id not in linked_ids
            ):
                continue
        matched_risks.append(item)

    if not matched_risks:
        valid_meetings = [m["meeting_id"] for m in customer_data.get("upcoming_meetings", [])]
        return ToolErrorResponse(
            error_code="NO_MATCHING_RISKS",
            message=(
                f"No infrastructure risks matched workstream='{request.workstream}', "
                f"min_severity='{request.min_severity}', meeting_id='{request.meeting_id}'."
            ),
            recovery_instruction=(
                "Broaden the query by setting workstream='ALL', min_severity='LOW', "
                "or using one of the valid meeting IDs returned in suggested_values."
            ),
            suggested_values=valid_meetings,
        ).model_dump()

    matched_risks.sort(key=lambda r: SEVERITY_ORDER[r.severity], reverse=True)
    critical_or_high = sum(1 for r in matched_risks if r.severity in {"CRITICAL", "HIGH"})

    response = InfraRisksResponse(
        customer_name=matched_key,
        workstream_filter=request.workstream,
        min_severity=request.min_severity,
        total_risks=len(matched_risks),
        critical_and_high_count=critical_or_high,
        risks=matched_risks,
    )
    return response.model_dump()
