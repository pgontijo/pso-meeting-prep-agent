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

"""Secure configuration loader using Google Cloud Secret Manager with local fallback.

Zero secrets or API keys are hardcoded in this module. When running on GCP with
``GOOGLE_CLOUD_PROJECT`` (or ``GCP_PROJECT_ID``) configured and Secret Manager
enabled, secrets are retrieved from Google Cloud Secret Manager before falling
back to local environment variables.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

logger = logging.getLogger(__name__)


class AppSettings(BaseModel):
    """Runtime settings for the PSO Meeting Preparation Agent."""

    gcp_project_id: str | None = Field(
        default=None,
        description="Google Cloud project ID (GOOGLE_CLOUD_PROJECT or GCP_PROJECT_ID).",
    )
    gcp_location: str = Field(
        default="us-central1",
        description="Vertex AI / GCP region.",
    )
    use_vertex_ai: bool = Field(
        default=True,
        description="Whether to invoke Gemini models through Vertex AI.",
    )
    fast_model: str = Field(
        default="gemini-2.5-flash",
        description="Low-latency Gemini model for routing and calendar lookup.",
    )
    pro_model: str = Field(
        default="gemini-2.5-pro",
        description="High-reasoning Gemini model for risk analysis and executive synthesis.",
    )
    session_db_url: str = Field(
        default="sqlite+aiosqlite:///./pso_sessions.db",
        description="SQLAlchemy async DB URL for DatabaseSessionService persistence.",
    )
    memory_db_path: str = Field(
        default="./pso_memory.db",
        description="Local SQLite file path for async consolidated long-term memory.",
    )
    enable_cloud_trace: bool = Field(
        default=False,
        description="Export OpenTelemetry spans to Google Cloud Trace when True.",
    )
    enable_local_console_trace: bool = Field(
        default=False,
        description="Print OpenTelemetry spans to console exporter when True.",
    )
    enable_cloud_dlp: bool = Field(
        default=False,
        description="Call Google Cloud DLP API in addition to deterministic regex PII redaction.",
    )
    use_secret_manager: bool = Field(
        default=False,
        description="Attempt Google Cloud Secret Manager lookups before env var fallback.",
    )
    briefing_webhook_secret_name: str = Field(
        default="pso-briefing-webhook-token",
        description="Secret Manager secret ID for optional briefing dispatch signing token.",
    )


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def fetch_secret_from_gcp(
    secret_id: str,
    project_id: str | None = None,
    version: str = "latest",
    client: Any | None = None,
) -> str | None:
    """Fetch a secret payload from Google Cloud Secret Manager.

    Args:
        secret_id: Secret name in Secret Manager (e.g., ``"pso-briefing-webhook-token"``).
        project_id: GCP project ID. Defaults to ``GOOGLE_CLOUD_PROJECT`` / ``GCP_PROJECT_ID``.
        version: Secret version identifier. Defaults to ``"latest"``.
        client: Optional injected ``SecretManagerServiceClient`` (useful for testing).

    Returns:
        The UTF-8 decoded secret string if accessible, or ``None`` if Secret Manager
        is unavailable or the secret does not exist (allowing safe fallback).
    """
    resolved_project = (
        project_id
        or os.getenv("GOOGLE_CLOUD_PROJECT")
        or os.getenv("GCP_PROJECT_ID")
    )
    if not resolved_project:
        return None

    try:
        if client is None:
            from google.cloud import secretmanager

            client = secretmanager.SecretManagerServiceClient()
        resource_name = (
            f"projects/{resolved_project}/secrets/{secret_id}/versions/{version}"
        )
        response = client.access_secret_version(request={"name": resource_name})
        return response.payload.data.decode("utf-8").strip()
    except Exception as exc:  # noqa: BLE001 - intentional graceful fallback
        logger.debug(
            "Secret Manager lookup skipped/failed for secret_id=%s (%s); using env fallback.",
            secret_id,
            type(exc).__name__,
        )
        return None


def get_secret(
    secret_id: str,
    env_var: str,
    default: str = "",
    *,
    project_id: str | None = None,
    use_secret_manager: bool | None = None,
    secret_client: Any | None = None,
) -> str:
    """Resolve a runtime secret via Google Cloud Secret Manager with env fallback.

    Resolution priority:
    1. Google Cloud Secret Manager (when ``use_secret_manager`` is enabled and a
       GCP project ID is set).
    2. Local environment variable ``env_var``.
    3. Provided ``default`` value (empty string by default; never hardcode keys).

    Args:
        secret_id: Google Cloud Secret Manager secret ID.
        env_var: Fallback environment variable name.
        default: Safe non-sensitive default when neither source defines the value.
        project_id: Optional explicit GCP project ID.
        use_secret_manager: Override whether to query Secret Manager first.
        secret_client: Optional Secret Manager client for unit testing.

    Returns:
        The resolved configuration value.
    """
    settings = get_settings()
    should_query_sm = (
        settings.use_secret_manager
        if use_secret_manager is None
        else use_secret_manager
    )
    if should_query_sm or secret_client is not None:
        sm_value = fetch_secret_from_gcp(
            secret_id=secret_id,
            project_id=project_id or settings.gcp_project_id,
            client=secret_client,
        )
        if sm_value:
            return sm_value

    return os.getenv(env_var, default)


@functools.lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Load and cache runtime application settings from environment variables."""
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GCP_PROJECT_ID")
    running_on_gcp = bool(
        os.getenv("K_SERVICE")
        or os.getenv("GOOGLE_CLOUD_AGENT_ENGINE_ID")
        or os.getenv("CLOUD_RUN_JOB")
    )
    return AppSettings(
        gcp_project_id=project_id,
        gcp_location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
        use_vertex_ai=_parse_bool(os.getenv("GOOGLE_GENAI_USE_VERTEXAI"), default=True),
        fast_model=os.getenv("PSO_FAST_MODEL", "gemini-2.5-flash"),
        pro_model=os.getenv("PSO_PRO_MODEL", "gemini-2.5-pro"),
        session_db_url=os.getenv(
            "SESSION_DB_URL", "sqlite+aiosqlite:///./pso_sessions.db"
        ),
        memory_db_path=os.getenv("MEMORY_DB_PATH", "./pso_memory.db"),
        enable_cloud_trace=_parse_bool(
            os.getenv("ENABLE_CLOUD_TRACE"),
            default=running_on_gcp
            or _parse_bool(os.getenv("GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY"), False),
        ),
        enable_local_console_trace=_parse_bool(
            os.getenv("ENABLE_LOCAL_CONSOLE_TRACE"), default=False
        ),
        enable_cloud_dlp=_parse_bool(os.getenv("ENABLE_CLOUD_DLP"), default=False),
        use_secret_manager=_parse_bool(
            os.getenv("USE_SECRET_MANAGER"), default=running_on_gcp
        ),
        briefing_webhook_secret_name=os.getenv(
            "BRIEFING_WEBHOOK_SECRET_NAME", "pso-briefing-webhook-token"
        ),
    )


def clear_settings_cache() -> None:
    """Clear cached settings (useful in tests that mutate environment variables)."""
    get_settings.cache_clear()
