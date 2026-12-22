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

# Secret Manager secret for runtime briefing webhook token (zero hardcoded keys in repo)
resource "google_secret_manager_secret" "briefing_webhook_token" {
  project   = var.project_id
  secret_id = "${var.project_name}-briefing-webhook-token"

  replication {
    auto {}
  }

  labels = {
    managed_by = "terraform"
    service    = var.project_name
  }

  depends_on = [google_project_service.services]
}

# Grant least-privilege Secret Accessor role to the Agent Identity principal
resource "google_secret_manager_secret_iam_member" "agent_identity_secret_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.briefing_webhook_token.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "principal://${google_vertex_ai_reasoning_engine.app.spec[0].effective_identity}"
}

# Grant Secret Accessor role to Vertex AI Service Agent
resource "google_secret_manager_secret_iam_member" "vertex_sa_secret_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.briefing_webhook_token.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_project_service_identity.vertex_sa.member
}
