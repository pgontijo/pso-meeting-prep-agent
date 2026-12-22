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

"""Briefing dispatch tool protected by an explicit Human-in-the-Loop (HITL) gate."""

from __future__ import annotations

import uuid
from typing import Any

from google.adk.tools.tool_context import ToolContext
from pydantic import ValidationError

from app.schemas import (
    BriefingDispatchRequest,
    BriefingDispatchResponse,
    ToolErrorResponse,
)

# Simulated audit ledger for synthetic briefings dispatched in-session
_DISPATCH_AUDIT_LOG: list[dict[str, Any]] = []


def get_dispatch_audit_log() -> list[dict[str, Any]]:
    """Return a copy of the in-memory synthetic dispatch audit log."""
    return list(_DISPATCH_AUDIT_LOG)


def send_meeting_prep_briefing(
    customer_name: str,
    recipient_emails: list[str],
    briefing_title: str,
    briefing_markdown: str,
    human_confirmed: bool = False,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Dispatch a prepared PSO meeting briefing ONLY after explicit human confirmation.

    This tool is protected by a two-layer Human-in-the-Loop (HITL) control:
    1. ``PolicyAndGuardrailPlugin.before_tool_callback`` intercepts calls lacking
       explicit human confirmation.
    2. This tool independently enforces ``human_confirmed=True`` (or ADK
       ``tool_context.tool_confirmation.confirmed``) before recording a simulated
       briefing dispatch.

    No external emails are transmitted; all dispatches are synthetic and recorded
    in the local audit trail and session state for safe lab demonstration.

    Args:
        customer_name: Fictional customer account name (e.g., ``"Acme Retail Corp"``).
        recipient_emails: List of synthetic recipient email addresses
            (for example, ``["jordan.rivera@pso-consulting.example.com"]``).
        briefing_title: Subject line for the executive meeting prep briefing.
        briefing_markdown: Full formatted markdown body of the executive briefing.
        human_confirmed: Explicit confirmation flag. MUST remain ``False`` on the
            first call so the human can review the briefing and recipients. Only
            set to ``True`` after the user explicitly approves sending.
        tool_context: Optional ADK :class:`ToolContext` injected automatically by
            the ADK runtime to inspect confirmation state and update session state.

    Returns:
        A dictionary matching :class:`app.schemas.BriefingDispatchResponse`
        (``status == "pending_human_confirmation"`` when awaiting approval, or
        ``status == "sent"`` once confirmed and logged) or
        :class:`app.schemas.ToolErrorResponse` if input validation fails.
    """
    try:
        request = BriefingDispatchRequest(
            customer_name=customer_name,
            recipient_emails=recipient_emails,
            briefing_title=briefing_title,
            briefing_markdown=briefing_markdown,
            human_confirmed=human_confirmed,
        )
    except ValidationError as exc:
        return ToolErrorResponse(
            error_code="INVALID_BRIEFING_PAYLOAD",
            message=f"Briefing payload validation failed: {exc.errors()[0]['msg']}",
            recovery_instruction=(
                "Provide a valid customer_name, at least one well-formed synthetic "
                "recipient email address, a briefing_title (>= 5 chars), and "
                "briefing_markdown (>= 20 chars)."
            ),
        ).model_dump()

    # Check both explicit argument and ADK native tool_confirmation if available
    adk_confirmed = bool(
        tool_context
        and getattr(tool_context, "tool_confirmation", None)
        and getattr(tool_context.tool_confirmation, "confirmed", False)
    )
    session_approved = bool(
        tool_context
        and hasattr(tool_context, "state")
        and tool_context.state.get("hitl_briefing_approved") is True
    )
    is_confirmed = request.human_confirmed or adk_confirmed or session_approved

    preview = request.briefing_markdown[:240] + (
        "..." if len(request.briefing_markdown) > 240 else ""
    )

    if not is_confirmed:
        return BriefingDispatchResponse(
            status="pending_human_confirmation",
            requires_confirmation=True,
            dispatch_id=None,
            customer_name=request.customer_name,
            recipients=request.recipient_emails,
            briefing_title=request.briefing_title,
            preview_excerpt=preview,
            message=(
                "HUMAN-IN-THE-LOOP GATE: Execution paused. This briefing has NOT been "
                "sent yet because explicit human approval is required."
            ),
            recovery_instruction=(
                "STOP immediately. Do NOT retry automatically. Show the user the "
                "recipient list, title, and briefing summary, and ask them to explicitly "
                "confirm (e.g., 'Yes, send the briefing'). Only call "
                "send_meeting_prep_briefing with human_confirmed=True after the user confirms."
            ),
        ).model_dump()

    dispatch_id = f"DISP-{uuid.uuid4().hex[:10].upper()}"
    audit_record = {
        "dispatch_id": dispatch_id,
        "customer_name": request.customer_name,
        "recipients": request.recipient_emails,
        "briefing_title": request.briefing_title,
        "mode": "synthetic_dry_run",
        "human_confirmed": True,
    }
    _DISPATCH_AUDIT_LOG.append(audit_record)

    if tool_context is not None and hasattr(tool_context, "state"):
        tool_context.state["last_briefing_dispatch_id"] = dispatch_id
        # Reset one-time HITL approval flag after dispatch completes
        tool_context.state["hitl_briefing_approved"] = False

    return BriefingDispatchResponse(
        status="sent",
        requires_confirmation=False,
        dispatch_id=dispatch_id,
        customer_name=request.customer_name,
        recipients=request.recipient_emails,
        briefing_title=request.briefing_title,
        preview_excerpt=preview,
        message=(
            f"Synthetic meeting preparation briefing '{request.briefing_title}' "
            f"successfully recorded under dispatch ID {dispatch_id} for "
            f"{len(request.recipient_emails)} recipient(s)."
        ),
        recovery_instruction=None,
    ).model_dump()
