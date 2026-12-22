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

"""Asynchronous background memory consolidation with PII redaction."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any

import aiosqlite
from google.adk.agents.callback_context import CallbackContext
from google.genai import types

from app.config import get_settings
from app.plugins.observability import PIIRedactor, configure_structured_logging

logger = configure_structured_logging()


class AsyncMemoryConsolidator:
    """Persists distilled, PII-redacted meeting prep memory in the background.

    Uses ``asyncio.create_task`` so long-term memory writes never add latency
    to the user-facing response turn.
    """

    def __init__(
        self,
        db_path: str | None = None,
        redactor: PIIRedactor | None = None,
    ) -> None:
        self.db_path = db_path or get_settings().memory_db_path
        self.redactor = redactor or PIIRedactor()
        self._pending_tasks: set[asyncio.Task[Any]] = set()

    async def _ensure_schema(self, conn: aiosqlite.Connection) -> None:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS consolidated_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                session_id TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                summary_json TEXT NOT NULL
            )
            """
        )
        await conn.commit()

    async def persist_snapshot(
        self,
        *,
        session_id: str,
        agent_name: str,
        customer_name: str,
        snapshot: dict[str, Any],
    ) -> None:
        """Write a PII-redacted memory snapshot to SQLite asynchronously."""
        redacted_snapshot = self.redactor.redact_payload(snapshot)
        created_at = datetime.now(UTC).isoformat()
        try:
            async with aiosqlite.connect(self.db_path) as conn:
                await self._ensure_schema(conn)
                await conn.execute(
                    """
                    INSERT INTO consolidated_memories
                        (created_at, session_id, agent_name, customer_name, summary_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        created_at,
                        session_id,
                        agent_name,
                        self.redactor.redact_text(customer_name),
                        json.dumps(redacted_snapshot, default=str),
                    ),
                )
                await conn.commit()
            logger.info(
                "async_memory_consolidated",
                session_id=session_id,
                agent_name=agent_name,
                customer_name=customer_name,
            )
        except Exception as exc:  # noqa: BLE001 - background task must never crash loop
            logger.error(
                "async_memory_consolidation_failed",
                session_id=session_id,
                agent_name=agent_name,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )

    def schedule_consolidation(
        self,
        *,
        session_id: str,
        agent_name: str,
        customer_name: str,
        snapshot: dict[str, Any],
    ) -> asyncio.Task[Any] | None:
        """Fire-and-forget background consolidation using ``asyncio.create_task``."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.debug("async_memory_skipped_no_running_loop", agent_name=agent_name)
            return None

        task = loop.create_task(
            self.persist_snapshot(
                session_id=session_id,
                agent_name=agent_name,
                customer_name=customer_name,
                snapshot=snapshot,
            )
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def flush_pending_tasks(self) -> None:
        """Await all in-flight background memory consolidation tasks."""
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)

    async def load_recent_memories(
        self, customer_name: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Retrieve the most recent consolidated memory snapshots for a customer."""
        async with aiosqlite.connect(self.db_path) as conn:
            await self._ensure_schema(conn)
            cursor = await conn.execute(
                """
                SELECT created_at, session_id, agent_name, customer_name, summary_json
                FROM consolidated_memories
                WHERE customer_name = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (customer_name, limit),
            )
            rows = await cursor.fetchall()
        return [
            {
                "created_at": row[0],
                "session_id": row[1],
                "agent_name": row[2],
                "customer_name": row[3],
                "summary": json.loads(row[4]),
            }
            for row in rows
        ]


_DEFAULT_CONSOLIDATOR = AsyncMemoryConsolidator()


def get_memory_consolidator() -> AsyncMemoryConsolidator:
    """Return the process-wide AsyncMemoryConsolidator instance."""
    return _DEFAULT_CONSOLIDATOR


async def async_memory_after_agent_callback(
    callback_context: CallbackContext,
) -> types.Content | None:
    """ADK ``after_agent_callback`` scheduling background memory consolidation.

    Extracts structured meeting preparation artifacts from session state and
    dispatches an asynchronous ``asyncio.create_task`` write without blocking
    the response stream back to the PSO Infrastructure Manager.
    """
    state = getattr(callback_context, "state", None)
    if state is None:
        return None

    briefing = state.get("executive_briefing")
    calendar_findings = state.get("calendar_findings")
    risk_analysis = state.get("infra_risk_analysis")

    if not any([briefing, calendar_findings, risk_analysis]):
        return None

    customer_name = "Acme Retail Corp"
    if isinstance(briefing, dict) and briefing.get("customer_name"):
        customer_name = str(briefing["customer_name"])
    elif hasattr(briefing, "customer_name"):
        customer_name = str(briefing.customer_name)

    snapshot = {
        "has_calendar_findings": bool(calendar_findings),
        "has_risk_analysis": bool(risk_analysis),
        "briefing_summary": (
            briefing.model_dump()
            if hasattr(briefing, "model_dump")
            else briefing
        ),
        "last_self_eval": state.get("last_self_eval"),
    }
    session_obj = getattr(callback_context, "session", None)
    session_id = str(getattr(session_obj, "id", "default-session"))
    agent_name = str(getattr(callback_context, "agent_name", "pso_meeting_prep_agent"))

    _DEFAULT_CONSOLIDATOR.schedule_consolidation(
        session_id=session_id,
        agent_name=agent_name,
        customer_name=customer_name,
        snapshot=snapshot,
    )
    return None
