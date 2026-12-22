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

"""Persistent session state store using ADK DatabaseSessionService or Vertex AI."""

from __future__ import annotations

import os
from typing import Any

from google.adk.sessions import BaseSessionService, DatabaseSessionService

from app.config import get_settings
from app.plugins.observability import configure_structured_logging

logger = configure_structured_logging()


def build_session_service(
    db_url: str | None = None,
) -> BaseSessionService:
    """Create a persistent ADK session service across conversation turns.

    Resolution order:
    1. Explicit ``db_url`` argument -> ``DatabaseSessionService(db_url=db_url)``
    2. ``GOOGLE_CLOUD_AGENT_ENGINE_ID`` env var -> ``VertexAiSessionService``
       (managed Vertex AI Agent Engine Sessions in GCP)
    3. ``SESSION_DB_URL`` env var or default SQLite database
       (``sqlite+aiosqlite:///./pso_sessions.db``) -> ``DatabaseSessionService``

    Args:
        db_url: Optional SQLAlchemy async connection URI (e.g., SQLite or PostgreSQL).

    Returns:
        An initialized :class:`BaseSessionService` providing cross-turn persistence.
    """
    settings = get_settings()

    if db_url:
        logger.info("session_service_initialized", backend="database", db_scheme=db_url.split(":")[0])
        return DatabaseSessionService(db_url=db_url)

    if agent_engine_id := os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_ID"):
        from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService

        logger.info(
            "session_service_initialized",
            backend="vertex_ai_session_service",
            agent_engine_id=agent_engine_id,
        )
        return VertexAiSessionService(
            project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
            location=os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_LOCATION")
            or os.environ.get("GOOGLE_CLOUD_LOCATION", settings.gcp_location),
            agent_engine_id=agent_engine_id,
        )

    resolved_url = settings.session_db_url
    logger.info(
        "session_service_initialized",
        backend="database_session_service",
        db_scheme=resolved_url.split(":")[0],
    )
    return DatabaseSessionService(db_url=resolved_url)


def get_session_backend_info() -> dict[str, Any]:
    """Return non-sensitive metadata describing the active session persistence mode."""
    settings = get_settings()
    if os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_ID"):
        return {
            "backend": "VertexAiSessionService",
            "persistent": True,
            "location": os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_LOCATION")
            or settings.gcp_location,
        }
    return {
        "backend": "DatabaseSessionService",
        "persistent": True,
        "db_scheme": settings.session_db_url.split(":")[0],
    }
