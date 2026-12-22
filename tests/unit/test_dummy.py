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

"""Unit test entrypoint inside tests/unit/ verifying core PSO agent invariants."""

from tests.test_unit import (  # noqa: F401
    test_async_memory_consolidation_redacts_pii_and_persists,
    test_briefing_dispatch_request_validates_emails,
    test_executive_briefing_output_schema,
    test_fetch_customer_infra_risks_sorted_by_severity,
    test_fetch_upcoming_customer_meetings_acme_success,
    test_fetch_upcoming_meetings_guided_error_invalid_inputs,
    test_fetch_upcoming_meetings_guided_error_unknown_customer,
    test_guardrail_plugin_blocks_hitl_tool_and_allows_after_approval,
    test_guardrail_plugin_blocks_prompt_injection,
    test_infra_risk_request_rejects_extra_fields,
    test_meeting_calendar_request_schema_validation,
    test_multi_agent_architecture_and_model_routing,
    test_observability_plugin_captures_intent_and_outcome,
    test_persistent_database_session_service,
    test_pii_redactor_masks_emails_phones_ips_and_api_keys,
    test_pii_redactor_supports_cloud_dlp_client_with_regex_safeguard,
    test_retrieve_infra_migration_risks_scoped_to_meeting_and_guided_error,
    test_secret_manager_precedence_and_env_fallback,
    test_send_meeting_prep_briefing_blocks_without_human_confirmation,
    test_send_meeting_prep_briefing_succeeds_after_human_confirmation,
    test_zero_print_statements_in_app_package,
)
