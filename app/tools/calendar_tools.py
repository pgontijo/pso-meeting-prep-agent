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

"""Calendar and historical meeting-note tools backed by synthetic JSON data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.schemas import (
    MeetingCalendarRequest,
    MeetingRecord,
    MeetingsLookupResponse,
    PastMeetingNote,
    ToolErrorResponse,
)

DATA_FILE_PATH = Path(__file__).resolve().parent.parent / "data" / "synthetic_meetings.json"
VALID_WORKSTREAMS = ["GKE", "VPC", "DR", "FinOps", "ALL"]


def _load_synthetic_dataset(data_path: Path = DATA_FILE_PATH) -> dict[str, Any]:
    """Load the synthetic PSO meeting dataset from disk."""
    with data_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _match_customer_key(customers: dict[str, Any], requested_name: str) -> str | None:
    """Case-insensitive and substring-tolerant customer lookup."""
    needle = requested_name.strip().lower()
    for key in customers:
        if key.lower() == needle:
            return key
    for key in customers:
        if needle in key.lower() or key.lower() in needle:
            return key
    return None


def fetch_upcoming_customer_meetings(
    customer_name: str,
    days_ahead: int = 7,
    workstream_filter: str = "ALL",
) -> dict[str, Any]:
    """Fetch upcoming PSO infrastructure meetings and past notes for a synthetic customer.

    Queries the local synthetic customer repository to retrieve scheduled cloud
    infrastructure meetings (GKE, VPC, Disaster Recovery, FinOps), attendees,
    agenda items, linked risk identifiers, and historical meeting context within
    the requested lookahead window.

    Args:
        customer_name: Name of the fictional customer account to query
            (for example, ``"Acme Retail Corp"``).
        days_ahead: Number of calendar days ahead to search, from ``1`` to ``90``.
            Defaults to ``7``.
        workstream_filter: Optional workstream scope. Must be one of ``"GKE"``,
            ``"VPC"``, ``"DR"``, ``"FinOps"``, or ``"ALL"``. Defaults to ``"ALL"``.

    Returns:
        A dictionary matching :class:`app.schemas.MeetingsLookupResponse` on success
        (``status == "success"`` with ``meetings``, ``past_meeting_notes``, and
        ``finops_summary``), or :class:`app.schemas.ToolErrorResponse`
        (``status == "error"`` with ``error_code`` and ``recovery_instruction``)
        when input validation fails, the customer is unknown, or no meetings match.
    """
    try:
        normalized_filter = workstream_filter.strip() if isinstance(workstream_filter, str) else "ALL"
        if normalized_filter.upper() == "ALL":
            normalized_filter = "ALL"
        elif normalized_filter.upper() == "FINOPS":
            normalized_filter = "FinOps"
        elif normalized_filter.upper() in {"GKE", "VPC", "DR"}:
            normalized_filter = normalized_filter.upper()

        request = MeetingCalendarRequest(
            customer_name=customer_name,
            days_ahead=days_ahead,
            workstream_filter=normalized_filter,  # type: ignore[arg-type]
        )
    except ValidationError as exc:
        return ToolErrorResponse(
            error_code="INVALID_CALENDAR_QUERY",
            message=f"Invalid calendar query parameters: {exc.errors()[0]['msg']}",
            recovery_instruction=(
                "Retry fetch_upcoming_customer_meetings with a non-empty customer_name "
                "(e.g., 'Acme Retail Corp'), days_ahead between 1 and 90, and "
                "workstream_filter in ['GKE', 'VPC', 'DR', 'FinOps', 'ALL']."
            ),
            suggested_values=VALID_WORKSTREAMS,
        ).model_dump()

    try:
        dataset = _load_synthetic_dataset()
    except (OSError, json.JSONDecodeError) as exc:
        return ToolErrorResponse(
            error_code="DATASET_UNAVAILABLE",
            message=f"Could not read synthetic meeting dataset: {exc}",
            recovery_instruction=(
                "Inform the user that the synthetic meeting dataset file is unavailable "
                "and verify app/data/synthetic_meetings.json exists and is valid JSON."
            ),
        ).model_dump()

    customers = dataset.get("customers", {})
    matched_key = _match_customer_key(customers, request.customer_name)
    if not matched_key:
        available = sorted(customers.keys())
        return ToolErrorResponse(
            error_code="CUSTOMER_NOT_FOUND",
            message=f"No synthetic customer record found matching '{request.customer_name}'.",
            recovery_instruction=(
                f"Do not fabricate meeting data. Explain that only synthetic demo accounts "
                f"are available ({', '.join(available)}) and ask the user if they want to "
                f"prepare meetings for '{available[0] if available else 'Acme Retail Corp'}'."
            ),
            suggested_values=available,
        ).model_dump()

    record = customers[matched_key]
    raw_meetings = record.get("upcoming_meetings", [])
    filtered = [
        MeetingRecord(**m)
        for m in raw_meetings
        if m.get("days_from_now", 999) <= request.days_ahead
        and (
            request.workstream_filter == "ALL"
            or m.get("workstream") == request.workstream_filter
        )
    ]

    if not filtered:
        return ToolErrorResponse(
            error_code="NO_MEETINGS_IN_WINDOW",
            message=(
                f"No upcoming meetings found for '{matched_key}' within {request.days_ahead} "
                f"day(s) for workstream '{request.workstream_filter}'."
            ),
            recovery_instruction=(
                "Retry with a wider days_ahead window (for example, days_ahead=14) or "
                "set workstream_filter='ALL' to inspect all scheduled sessions."
            ),
            suggested_values=["ALL", "GKE", "VPC", "DR", "FinOps"],
        ).model_dump()

    notes = [PastMeetingNote(**n) for n in record.get("past_meeting_notes", [])]
    response = MeetingsLookupResponse(
        customer_name=matched_key,
        engagement_name=record.get("engagement_name", ""),
        days_ahead=request.days_ahead,
        workstream_filter=request.workstream_filter,
        meetings_count=len(filtered),
        meetings=filtered,
        past_meeting_notes=notes,
        finops_summary=record.get("finops_summary", {}),
    )
    return response.model_dump()
