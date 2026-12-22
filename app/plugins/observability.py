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

"""Observability plugin: structured JSON logging, Intent vs. Outcome capture,
OpenTelemetry distributed tracing, and active PII redaction (Cloud DLP + regex).
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from typing import Any

import structlog
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

from app.config import get_settings

# =============================================================================
# PII Redaction Pipeline (Google Cloud DLP API + Deterministic Regex Fallback)
# =============================================================================

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Private key blocks
    (
        re.compile(
            r"-----BEGIN [A-Z ]+PRIVATE KEY-----[\s\S]+?-----END [A-Z ]+PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # Google Cloud API keys
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_API_KEY]"),
    # Bearer / OAuth tokens
    (
        re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
        r"\1[REDACTED_TOKEN]",
    ),
    # Generic secret assignments (api_key=..., secret: ..., password=...)
    (
        re.compile(
            r"(?i)\b(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9\-._~+/=]{8,}['\"]?"
        ),
        r"\1=[REDACTED_SECRET]",
    ),
    # Email addresses
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # SSN-style identifiers
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    # Phone numbers (US and international formats)
    (
        re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
        ),
        "[REDACTED_PHONE]",
    ),
    # IPv4 addresses
    (
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
        "[REDACTED_IP]",
    ),
]


class PIIRedactor:
    """Active PII and secret redaction pipeline for logs, traces, and memory.

    Supports optional Google Cloud DLP de-identification when ``enable_cloud_dlp``
    and ``project_id`` are configured, always followed by deterministic regex
    redaction so sensitive fields are never emitted even offline.
    """

    def __init__(
        self,
        *,
        enable_cloud_dlp: bool | None = None,
        project_id: str | None = None,
        dlp_client: Any | None = None,
    ) -> None:
        settings = get_settings()
        self.project_id = project_id or settings.gcp_project_id
        self.enable_cloud_dlp = (
            settings.enable_cloud_dlp
            if enable_cloud_dlp is None
            else enable_cloud_dlp
        )
        self._dlp_client = dlp_client

    def _redact_with_cloud_dlp(self, text: str) -> str:
        """Apply Google Cloud DLP de-identification when enabled and reachable."""
        if not self.enable_cloud_dlp or not self.project_id or not text:
            return text
        try:
            if self._dlp_client is None:
                from google.cloud import dlp_v2

                self._dlp_client = dlp_v2.DlpServiceClient()

            parent = f"projects/{self.project_id}"
            inspect_config = {
                "info_types": [
                    {"name": "EMAIL_ADDRESS"},
                    {"name": "PHONE_NUMBER"},
                    {"name": "IP_ADDRESS"},
                    {"name": "CREDIT_CARD_NUMBER"},
                    {"name": "GCP_API_KEY"},
                ]
            }
            deidentify_config = {
                "info_type_transformations": {
                    "transformations": [
                        {
                            "primitive_transformation": {
                                "replace_with_info_type_config": {}
                            }
                        }
                    ]
                }
            }
            response = self._dlp_client.deidentify_content(
                request={
                    "parent": parent,
                    "deidentify_config": deidentify_config,
                    "inspect_config": inspect_config,
                    "item": {"value": text},
                }
            )
            return response.item.value
        except Exception:  # noqa: BLE001 - deterministic regex fallback always follows
            return text

    def redact_text(self, text: str) -> str:
        """Mask emails, phones, IPs, SSNs, API keys, and tokens in text."""
        if not text:
            return text
        sanitized = self._redact_with_cloud_dlp(text)
        for pattern, replacement in _PII_PATTERNS:
            sanitized = pattern.sub(replacement, sanitized)
        return sanitized

    def redact_payload(self, payload: Any) -> Any:
        """Recursively redact PII across nested dicts, lists, and strings."""
        if isinstance(payload, str):
            return self.redact_text(payload)
        if isinstance(payload, dict):
            return {k: self.redact_payload(v) for k, v in payload.items()}
        if isinstance(payload, list):
            return [self.redact_payload(item) for item in payload]
        if isinstance(payload, tuple):
            return tuple(self.redact_payload(item) for item in payload)
        return payload


# =============================================================================
# OpenTelemetry Distributed Tracing
# =============================================================================

_TRACING_CONFIGURED = False


def setup_tracing(
    *,
    service_name: str = "pso-meeting-prep-agent",
    project_id: str | None = None,
    enable_cloud_trace: bool | None = None,
    enable_console_exporter: bool | None = None,
) -> trace.Tracer:
    """Configure OpenTelemetry tracing with Cloud Trace or local Console exporter.

    Returns:
        An OpenTelemetry :class:`trace.Tracer` scoped to this agent service.
    """
    global _TRACING_CONFIGURED

    if not _TRACING_CONFIGURED:
        settings = get_settings()
        resolved_project = project_id or settings.gcp_project_id
        use_cloud = (
            settings.enable_cloud_trace
            if enable_cloud_trace is None
            else enable_cloud_trace
        )
        use_console = (
            settings.enable_local_console_trace
            if enable_console_exporter is None
            else enable_console_exporter
        )

        existing_provider = trace.get_tracer_provider()
        if isinstance(existing_provider, TracerProvider):
            provider = existing_provider
        else:
            resource = Resource.create(
                {
                    "service.name": service_name,
                    "service.version": os.getenv("AGENT_VERSION", "0.1.0"),
                }
            )
            provider = TracerProvider(resource=resource)
            trace.set_tracer_provider(provider)

        exporter_attached = False
        if use_cloud and resolved_project:
            try:
                from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

                cloud_exporter = CloudTraceSpanExporter(project_id=resolved_project)
                provider.add_span_processor(BatchSpanProcessor(cloud_exporter))
                exporter_attached = True
            except Exception:  # noqa: BLE001 - fall back safely if offline
                exporter_attached = False

        if not exporter_attached and use_console:
            provider.add_span_processor(
                SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stderr))
            )

        _TRACING_CONFIGURED = True

    return trace.get_tracer(service_name)


def _get_active_trace_context() -> dict[str, str]:
    """Extract active OpenTelemetry trace_id and span_id as hex strings."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span else None
    if ctx and ctx.is_valid:
        return {
            "trace_id": f"{ctx.trace_id:032x}",
            "span_id": f"{ctx.span_id:016x}",
        }
    return {"trace_id": "0" * 32, "span_id": "0" * 16}


# =============================================================================
# Structured JSON Logging (structlog, zero print() calls)
# =============================================================================

_LOGGING_CONFIGURED = False


def _inject_trace_context(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Structlog processor attaching OpenTelemetry trace_id, span_id, and service."""
    trace_ctx = _get_active_trace_context()
    event_dict.setdefault("trace_id", trace_ctx["trace_id"])
    event_dict.setdefault("span_id", trace_ctx["span_id"])
    event_dict.setdefault("service", "pso-meeting-prep-agent")
    return event_dict


def configure_structured_logging(level: int = logging.INFO) -> structlog.BoundLogger:
    """Configure structlog to emit machine-parseable JSON logs (no print statements)."""
    global _LOGGING_CONFIGURED
    if not _LOGGING_CONFIGURED:
        logging.basicConfig(
            format="%(message)s",
            stream=sys.stderr,
            level=level,
            force=False,
        )
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.stdlib.add_log_level,
                structlog.processors.TimeStamper(fmt="iso", utc=True),
                _inject_trace_context,
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(level),
            context_class=dict,
            logger_factory=structlog.WriteLoggerFactory(file=sys.stderr),
            cache_logger_on_first_use=True,
        )
        _LOGGING_CONFIGURED = True
    return structlog.get_logger("pso_meeting_prep_agent")


# =============================================================================
# ADK Observability Plugin (Intent vs. Outcome + Spans + PII Redaction)
# =============================================================================


class ObservabilityPlugin(BasePlugin):
    """ADK plugin providing structured JSON logs, distributed tracing, and PII redaction.

    Captures explicit **Intent** in ``before_tool_callback`` and **Outcome** in
    ``after_tool_callback`` / ``on_tool_error_callback`` linked by OpenTelemetry
    ``trace_id`` and ``span_id``.
    """

    def __init__(
        self,
        name: str = "pso_observability_plugin",
        redactor: PIIRedactor | None = None,
    ) -> None:
        super().__init__(name=name)
        self.logger = configure_structured_logging()
        self.tracer = setup_tracing()
        self.redactor = redactor or PIIRedactor()
        self._agent_timers: dict[str, tuple[float, trace.Span]] = {}
        self._tool_timers: dict[str, tuple[float, trace.Span, dict[str, Any]]] = {}

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        """Start an OpenTelemetry span and log structured agent_start metadata."""
        key = f"{getattr(callback_context, 'invocation_id', 'inv')}:{agent.name}"
        span = self.tracer.start_span(
            f"agent.invoke.{agent.name}",
            attributes={
                "gen_ai.agent.name": agent.name,
                "pso.invocation_id": str(getattr(callback_context, "invocation_id", "")),
            },
        )
        self._agent_timers[key] = (time.perf_counter(), span)
        ctx = span.get_span_context()
        self.logger.info(
            "agent_invocation_started",
            agent_name=agent.name,
            invocation_id=str(getattr(callback_context, "invocation_id", "")),
            trace_id=f"{ctx.trace_id:032x}" if ctx.is_valid else "0" * 32,
            span_id=f"{ctx.span_id:016x}" if ctx.is_valid else "0" * 16,
        )
        return None

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        """Close the agent span and emit structured latency telemetry."""
        key = f"{getattr(callback_context, 'invocation_id', 'inv')}:{agent.name}"
        entry = self._agent_timers.pop(key, None)
        latency_ms = 0.0
        trace_id = "0" * 32
        span_id = "0" * 16
        if entry is not None:
            start_ts, span = entry
            latency_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
            span.set_attribute("pso.latency_ms", latency_ms)
            ctx = span.get_span_context()
            if ctx.is_valid:
                trace_id = f"{ctx.trace_id:032x}"
                span_id = f"{ctx.span_id:016x}"
            span.end()

        self.logger.info(
            "agent_invocation_completed",
            agent_name=agent.name,
            invocation_id=str(getattr(callback_context, "invocation_id", "")),
            latency_ms=latency_ms,
            trace_id=trace_id,
            span_id=span_id,
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Capture explicit tool INTENT with PII-redacted arguments before execution."""
        call_id = (
            getattr(tool_context, "function_call_id", None)
            or f"{tool.name}:{time.time_ns()}"
        )
        redacted_args = self.redactor.redact_payload(tool_args)
        span = self.tracer.start_span(
            f"tool.execute.{tool.name}",
            attributes={
                "gen_ai.tool.name": tool.name,
                "gen_ai.agent.name": str(getattr(tool_context, "agent_name", "unknown")),
                "pso.phase": "intent",
            },
        )
        self._tool_timers[call_id] = (time.perf_counter(), span, redacted_args)
        ctx = span.get_span_context()

        self.logger.info(
            "tool_intent_captured",
            phase="intent",
            tool_name=tool.name,
            agent_name=str(getattr(tool_context, "agent_name", "unknown")),
            intended_args=redacted_args,
            trace_id=f"{ctx.trace_id:032x}" if ctx.is_valid else "0" * 32,
            span_id=f"{ctx.span_id:016x}" if ctx.is_valid else "0" * 16,
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Capture tool OUTCOME and compare against recorded INTENT with latency."""
        call_id = getattr(tool_context, "function_call_id", None) or ""
        entry = self._tool_timers.pop(call_id, None)
        latency_ms = 0.0
        intended_args = self.redactor.redact_payload(tool_args)
        trace_id = "0" * 32
        span_id = "0" * 16

        outcome_status = (
            result.get("status", "success") if isinstance(result, dict) else "success"
        )
        if outcome_status == "pending_human_confirmation":
            alignment = "paused_for_hitl_confirmation"
        elif outcome_status == "error":
            alignment = "guided_error_recovery"
        else:
            alignment = "intent_fulfilled"

        if entry is not None:
            start_ts, span, intended_args = entry
            latency_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
            span.set_attribute("pso.latency_ms", latency_ms)
            span.set_attribute("pso.outcome_status", str(outcome_status))
            span.set_attribute("pso.intent_alignment", alignment)
            ctx = span.get_span_context()
            if ctx.is_valid:
                trace_id = f"{ctx.trace_id:032x}"
                span_id = f"{ctx.span_id:016x}"
            span.end()

        redacted_result = self.redactor.redact_payload(result)
        summary_str = str(redacted_result)[:400]

        self.logger.info(
            "tool_outcome_captured",
            phase="outcome",
            tool_name=tool.name,
            agent_name=str(getattr(tool_context, "agent_name", "unknown")),
            intended_args=intended_args,
            outcome_status=outcome_status,
            intent_outcome_alignment=alignment,
            outcome_summary=summary_str,
            latency_ms=latency_ms,
            trace_id=trace_id,
            span_id=span_id,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Log unexpected tool errors as structured outcomes and recover cleanly."""
        call_id = getattr(tool_context, "function_call_id", None) or ""
        entry = self._tool_timers.pop(call_id, None)
        latency_ms = 0.0
        if entry is not None:
            start_ts, span, _ = entry
            latency_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
            span.record_exception(error)
            span.end()

        self.logger.error(
            "tool_error_outcome",
            phase="outcome",
            tool_name=tool.name,
            agent_name=str(getattr(tool_context, "agent_name", "unknown")),
            error_type=type(error).__name__,
            error_message=self.redactor.redact_text(str(error)),
            latency_ms=latency_ms,
        )
        return {
            "status": "error",
            "error_code": "UNEXPECTED_TOOL_ERROR",
            "message": f"Tool '{tool.name}' encountered an internal error.",
            "recovery_instruction": (
                "Apologize briefly, explain that the tool failed temporarily, and do not "
                "fabricate missing data."
            ),
        }
