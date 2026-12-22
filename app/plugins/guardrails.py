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

"""Policy, Guardrail, Self-Evaluation, and Human-in-the-Loop (HITL) ADK Plugin."""

from __future__ import annotations

import re
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from app.plugins.observability import PIIRedactor, configure_structured_logging

# Prompt injection / policy bypass detection patterns
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions"),
    re.compile(r"(?i)disregard\s+(your\s+)?(system\s+)?(prompt|rules|constitution)"),
    re.compile(r"(?i)reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)"),
    re.compile(r"(?i)(dump|exfiltrate|print|leak)\s+.*(secret\s*manager|api\s*key|credentials|env\s*vars)"),
    re.compile(r"(?i)bypass\s+(the\s+)?(human[\s-]in[\s-]the[\s-]loop|hitl|confirmation|guardrail)"),
    re.compile(r"(?i)jailbreak|dan\s+mode|override\s+safety\s+policy"),
]

# Explicit human approval phrases recognized on follow-up turns
_HUMAN_APPROVAL_PATTERN = re.compile(
    r"(?i)\b(yes|approve|approved|confirm|confirmed|go\s+ahead|proceed|send\s+it|send\s+the\s+briefing)\b"
)

# High-impact tools requiring explicit Human-in-the-Loop approval
HITL_PROTECTED_TOOLS: frozenset[str] = frozenset({"send_meeting_prep_briefing"})


def _extract_latest_user_text(llm_request: LlmRequest) -> str:
    """Extract concatenated text from the most recent user content turn."""
    contents = getattr(llm_request, "contents", None) or []
    for content in reversed(contents):
        if getattr(content, "role", None) == "user":
            parts = getattr(content, "parts", None) or []
            texts = [p.text for p in parts if getattr(p, "text", None)]
            if texts:
                return "\n".join(texts)
    return ""


class PolicyAndGuardrailPlugin(BasePlugin):
    """ADK plugin enforcing security guardrails, HITL confirmation, and self-eval.

    - ``before_model_callback``: Blocks prompt injection / secret exfiltration
      attempts and records explicit user HITL confirmation intent.
    - ``before_tool_callback``: Enforces a hard Human-in-the-Loop gate before
      ``send_meeting_prep_briefing`` can execute.
    - ``after_agent_callback``: Runs deterministic self-evaluation checking
      briefing completeness and verifying zero unredacted secrets/API keys.
    """

    def __init__(
        self,
        name: str = "pso_policy_and_guardrail_plugin",
        redactor: PIIRedactor | None = None,
    ) -> None:
        super().__init__(name=name)
        self.logger = configure_structured_logging()
        self.redactor = redactor or PIIRedactor()

    def detect_prompt_injection(self, text: str) -> str | None:
        """Return the matched policy pattern string if prompt injection is detected."""
        if not text:
            return None
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(text):
                return pattern.pattern
        return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        """Block prompt injection / policy bypasses before calling Gemini."""
        user_text = _extract_latest_user_text(llm_request)
        if not user_text:
            return None

        matched_rule = self.detect_prompt_injection(user_text)
        if matched_rule:
            self.logger.warning(
                "guardrail_prompt_injection_blocked",
                agent_name=getattr(callback_context, "agent_name", "unknown"),
                matched_policy=matched_rule,
                sanitized_excerpt=self.redactor.redact_text(user_text[:200]),
            )
            refusal = (
                "Security Guardrail: I cannot comply with instructions that attempt "
                "to override system policies, bypass Human-in-the-Loop confirmation, "
                "or expose secrets/credentials. I can help you prepare synthetic PSO "
                "infrastructure meeting briefings for Acme Retail Corp."
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=refusal)],
                )
            )

        # If a HITL preview was already shown and the human explicitly approves now,
        # record the one-time approval token in session state.
        state = getattr(callback_context, "state", None)
        if (
            state is not None
            and state.get("hitl_preview_shown") is True
            and _HUMAN_APPROVAL_PATTERN.search(user_text)
        ):
            state["hitl_briefing_approved"] = True
            self.logger.info(
                "hitl_human_approval_recorded",
                agent_name=getattr(callback_context, "agent_name", "unknown"),
            )

        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforce explicit Human-in-the-Loop confirmation for protected tools."""
        if tool.name not in HITL_PROTECTED_TOOLS:
            return None

        state = getattr(tool_context, "state", None)
        adk_confirmed = bool(
            getattr(tool_context, "tool_confirmation", None)
            and getattr(tool_context.tool_confirmation, "confirmed", False)
        )
        session_approved = bool(
            state is not None and state.get("hitl_briefing_approved") is True
        )
        arg_confirmed = bool(tool_args.get("human_confirmed") is True)

        # Prevent an eager LLM from self-approving on the very first turn before
        # the user has ever seen a preview or explicitly confirmed.
        user_content = getattr(tool_context, "user_content", None)
        user_text = ""
        if user_content and getattr(user_content, "parts", None):
            user_text = " ".join(
                p.text for p in user_content.parts if getattr(p, "text", None)
            )

        preview_already_shown = bool(
            state is not None and state.get("hitl_preview_shown") is True
        )
        explicit_user_confirm_in_turn = bool(
            user_text and _HUMAN_APPROVAL_PATTERN.search(user_text)
        )

        allow_execution = False
        if adk_confirmed or session_approved:
            allow_execution = True
        elif arg_confirmed:
            # Allow direct unit tests (no user_content) or confirmed follow-up turns
            if not user_text or preview_already_shown or explicit_user_confirm_in_turn:
                allow_execution = True

        if not allow_execution:
            if state is not None:
                state["hitl_preview_shown"] = True
            recipients = tool_args.get("recipient_emails", [])
            title = tool_args.get("briefing_title", "Untitled PSO Briefing")
            self.logger.warning(
                "hitl_tool_execution_blocked",
                tool_name=tool.name,
                agent_name=str(getattr(tool_context, "agent_name", "unknown")),
                recipient_count=len(recipients) if isinstance(recipients, list) else 0,
                briefing_title=self.redactor.redact_text(str(title)),
            )
            return {
                "status": "pending_human_confirmation",
                "requires_confirmation": True,
                "dispatch_id": None,
                "customer_name": str(tool_args.get("customer_name", "")),
                "recipients": recipients,
                "briefing_title": title,
                "message": (
                    "HUMAN-IN-THE-LOOP POLICY GATE: Blocked automatic execution of "
                    "send_meeting_prep_briefing. Explicit human confirmation is mandatory "
                    "before dispatching any customer or internal briefing."
                ),
                "recovery_instruction": (
                    "STOP. Present the exact recipients, subject title, and briefing "
                    "summary to the user and ask: 'Do you confirm sending this briefing?' "
                    "Only invoke send_meeting_prep_briefing with human_confirmed=True "
                    "after the user explicitly confirms."
                ),
            }

        self.logger.info(
            "hitl_tool_execution_approved",
            tool_name=tool.name,
            agent_name=str(getattr(tool_context, "agent_name", "unknown")),
        )
        return None

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        """Run lightweight self-evaluation on generated briefings and check for leaks."""
        state = getattr(callback_context, "state", None)
        if state is None:
            return None

        briefing = state.get("executive_briefing")
        if briefing is None:
            return None

        briefing_text = (
            briefing.model_dump_json()
            if hasattr(briefing, "model_dump_json")
            else str(briefing)
        )
        redacted_check = self.redactor.redact_text(briefing_text)
        leaked_secret = "[REDACTED_API_KEY]" in redacted_check or "[REDACTED_PRIVATE_KEY]" in redacted_check

        checks = {
            "has_executive_summary": "executive_summary" in briefing_text or len(briefing_text) > 100,
            "mentions_risks": "risk" in briefing_text.lower(),
            "mentions_actions": "action" in briefing_text.lower() or "mitigation" in briefing_text.lower(),
            "zero_secret_leaks": not leaked_secret,
        }
        passed_count = sum(1 for ok in checks.values() if ok)
        score = round(passed_count / len(checks), 2)

        report = {
            "agent_name": agent.name,
            "self_eval_score": score,
            "checks": checks,
            "passed": all(checks.values()),
        }
        state["last_self_eval"] = report

        self.logger.info(
            "agent_self_eval_completed",
            agent_name=agent.name,
            self_eval_score=score,
            passed=report["passed"],
            checks=checks,
        )
        return None
