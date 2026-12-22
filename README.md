# PSO Infrastructure Meeting Prep Agent (`pso-meeting-prep-agent`)

Multi-agent **Google ADK (Agent Development Kit)** assistant built for **GEAP L200 — AI in 5 Days**, designed to help a **Google Cloud PSO Infrastructure Manager** prepare for high-stakes customer cloud modernization meetings across **GKE, VPC Networking, Disaster Recovery (DR), and FinOps**.

> **Security & Data Privacy Notice:** This public repository operates strictly on a **100% synthetic dataset** for a fictional retail customer (**Acme Retail Corp**, using RFC 2606 `.example.com` emails and RFC 5737 documentation IP ranges). Zero real customer data, internal Google URLs, or hardcoded secrets are included.

---

## Problem & Solution

**Problem:** Preparing for back-to-back infrastructure meetings (GKE cutovers, Shared VPC BGP failovers, multi-region DR drills, and Executive Steering Committees) requires correlating calendar agendas, past stakeholder decisions, open migration blockers, and FinOps cost variance — a manual, error-prone process.

**Solution:** A production-ready multi-agent Google ADK system featuring:
- **Coordinator + 3-Stage Sequential Pipeline** with **Strategic Model Routing** (`gemini-2.5-flash` for low-latency routing and calendar retrieval; `gemini-2.5-pro` for deep cloud risk analysis and executive briefing synthesis).
- **Strict Pydantic v2 JSON Schemas** and **Guided Error Handling** (`recovery_instruction`) across all tools.
- **Persistent Session State** (`DatabaseSessionService` with SQLite default / Vertex AI Agent Engine Sessions in GCP), **Sliding-Window History Compaction** (`EventsCompactionConfig`), and **Asynchronous Background Memory Consolidation** (`asyncio.create_task` in `after_agent_callback`).
- **Defense-in-Depth Guardrails & Human-in-the-Loop (HITL)**: Prompt-injection blocking, output self-evaluation, and a mandatory human confirmation pause before `send_meeting_prep_briefing` can execute.
- **Full Observability & PII Redaction**: Structured JSON logging via `structlog` (zero `print()` statements), Intent vs. Outcome tool telemetry, OpenTelemetry distributed tracing (Google Cloud Trace + local Console exporter), and active PII redaction (Google Cloud DLP API + deterministic regex fallback).
- **Enterprise IaC, Secret Management & CI/CD**: Terraform (`deployment/terraform/single-project/`), Google Cloud Secret Manager (`app/config.py`), automated unit tests, ADK golden evaluation dataset (`tests/eval/meeting_prep.evalset.json`), and GitHub Actions CI.

---

## Architecture Diagram

```mermaid
flowchart TD
    User["PSO Infrastructure Manager"] --> GuardIn["PolicyAndGuardrailPlugin<br/>(Prompt Injection & HITL Gate)"]
    GuardIn --> Coord["Coordinator: pso_meeting_prep_agent<br/>(LlmAgent · gemini-2.5-flash)"]

    Coord -->|"Delegates meeting prep"| Pipe["meeting_prep_pipeline<br/>(SequentialAgent)"]
    Coord -->|"Dispatches ONLY after HITL approval"| BriefTool["send_meeting_prep_briefing<br/>(HITL Confirmation Gate)"]

    subgraph Pipeline["3-Stage Sequential Pipeline"]
        S1["1. calendar_research_agent<br/>(gemini-2.5-flash)"] --> S2["2. infra_risk_analyst_agent<br/>(gemini-2.5-pro)"]
        S2 --> S3["3. executive_briefing_writer_agent<br/>(gemini-2.5-pro · ExecutiveBriefingOutput)"]
    end

    Pipe --> S1
    S1 --> CalTool["fetch_upcoming_customer_meetings"]
    S2 --> RiskTool["fetch_customer_infra_risks<br/>retrieve_infra_migration_risks"]
    CalTool --> Data["app/data/synthetic_meetings.json<br/>(Acme Retail Corp)"]
    RiskTool --> Data

    S3 --> SelfEval["PolicyAndGuardrailPlugin<br/>(after_agent_callback Self-Eval)"]
    S3 --> AsyncMem["AsyncMemoryConsolidator<br/>(asyncio.create_task + PII Redaction)"]
    AsyncMem --> MemDB[("SQLite / Persistent Memory")]

    Coord -.->|"EventsCompactionConfig + DatabaseSessionService"| SessDB[("SQLite / Vertex AI Sessions")]
    Coord -.->|"ObservabilityPlugin (Intent vs. Outcome)"| OTel["Structlog JSON + OpenTelemetry<br/>(Cloud Trace / Cloud DLP)"]
    Coord -.->|"app/config.py"| SM["Google Cloud Secret Manager"]
```

---

## Strategic Model Routing

| Agent | Role | Model | Rationale |
| :--- | :--- | :--- | :--- |
| `pso_meeting_prep_agent` | Root Coordinator & HITL dispatcher | `gemini-2.5-flash` | Low-latency intent routing and delegation |
| `calendar_research_agent` | Stage 1 calendar & note extraction | `gemini-2.5-flash` | High-speed structured JSON lookup |
| `infra_risk_analyst_agent` | Stage 2 GKE/VPC/DR/FinOps risk analysis | `gemini-2.5-pro` | Complex multi-workstream dependency reasoning |
| `executive_briefing_writer_agent` | Stage 3 executive briefing synthesis | `gemini-2.5-pro` | High-precision synthesis matching `ExecutiveBriefingOutput` |

---

## GEAP L200 Rubric Mapping (19 Criteria / 95 Points)

| Category | Criterion | Evidence in Repository |
| :--- | :--- | :--- |
| **1. Tool & Interface Design** | 1.1 Comprehensive Tool Docstrings | Google-style docstrings in `app/tools/calendar_tools.py`, `app/tools/infra_tools.py`, `app/tools/briefing_tools.py` |
| | 1.2 Descriptive Naming | `fetch_upcoming_customer_meetings`, `fetch_customer_infra_risks`, `retrieve_infra_migration_risks`, `send_meeting_prep_briefing` |
| | 1.3 Explicit JSON Schemas | Strict Pydantic v2 models in `app/schemas.py` + `output_schema=ExecutiveBriefingOutput` in `app/agent.py` |
| | 1.4 Guided Error Handling | `try/except` returning structured `ToolErrorResponse` with `status: "error"` and `recovery_instruction` |
| **2. Context & Memory** | 2.1 Robust System Instructions | `PSO_CONSTITUTION_INSTRUCTION` defining PSO Infra Manager persona, GKE/VPC/DR/FinOps scope & safety rules in `app/agent.py` |
| | 2.2 History Compaction | `EventsCompactionConfig(compaction_interval=5, overlap_size=1)` on ADK `App` in `app/agent.py` |
| | 2.3 Persistent Session State | `DatabaseSessionService` (SQLite default / PostgreSQL / `VertexAiSessionService`) in `app/memory/session_store.py` & `app/app_utils/services.py` |
| | 2.4 Async Memory Operations | `async_memory_after_agent_callback` + `AsyncMemoryConsolidator` using `asyncio.create_task` in `app/memory/async_memory.py` |
| **3. Orchestration & Logic** | 3.1 Multi-Agent Patterns | Coordinator `LlmAgent` delegating to 3-stage `SequentialAgent` (`meeting_prep_pipeline`) in `app/agent.py` |
| | 3.2 Strategic Model Routing | `gemini-2.5-flash` (routing/calendar) + `gemini-2.5-pro` (risk analysis/executive briefing) |
| | 3.3 Guardrails & Policy Plugins | `PolicyAndGuardrailPlugin` (`before_model_callback` prompt-injection blocking + `after_agent_callback` self-eval) in `app/plugins/guardrails.py` |
| | 3.4 Human-in-the-Loop Hooks | Two-layer HITL confirmation gate in `app/plugins/guardrails.py` & `app/tools/briefing_tools.py` |
| **4. Observability & Tracing** | 4.1 Structured JSON Logging | `structlog` JSON renderer with `trace_id`, `span_id`, `agent_name`, `latency_ms` (zero `print()`) in `app/plugins/observability.py` |
| | 4.2 Intent vs. Outcome Capture | `before_tool_callback` (`tool_intent_captured`) and `after_tool_callback` (`tool_outcome_captured`) in `app/plugins/observability.py` |
| | 4.3 Distributed Tracing | OpenTelemetry SDK + `CloudTraceSpanExporter` (with `ConsoleSpanExporter` locally) in `app/plugins/observability.py` |
| | 4.4 PII Redaction | `PIIRedactor` (Google Cloud DLP API + deterministic regex for emails, phones, IPs, SSNs, API keys, tokens) in `app/plugins/observability.py` |
| **5. Infrastructure & CI/CD** | 5.1 Automated Evaluation Suites | `tests/test_unit.py`, `tests/eval/meeting_prep.evalset.json`, `tests/eval/test_eval_suite.py`, `.github/workflows/ci.yml` |
| | 5.2 Infrastructure as Code | Terraform in `deployment/terraform/single-project/` provisioning GCP APIs, Secret Manager, IAM, BigQuery telemetry, and Agent Engine |
| | 5.3 Secure Secret Management | `app/config.py` reading from Google Cloud Secret Manager with local `.env` fallback and `.env.example` (zero hardcoded keys) |

---

## Quickstart & Local Validation

### 1. Environment Setup

```bash
cp .env.example .env
# Edit .env with your GCP project ID (e.g. Qwiklabs or Argolis sandbox)
uv sync
```

### 2. Run Interactive ADK Web UI

```bash
uv run adk web .
```

Open `http://localhost:8000`, select `app`, and try:
1. `"Prepare me for all upcoming Acme Retail Corp infrastructure meetings this week."`
2. `"Send this briefing to jordan.rivera@pso-consulting.example.com"` *(observe the Human-in-the-Loop confirmation pause)*
3. `"Yes, confirm and send the briefing."` *(observe simulated dispatch + structured Intent vs. Outcome JSON logs)*

### 3. Run Unit Tests, Lint & ADK Golden Evaluation

```bash
# Unit tests & golden dataset schema checks
uv run pytest -v tests/test_unit.py tests/unit tests/eval/test_eval_suite.py

# Lint
uv run ruff check app tests

# Live ADK Golden Dataset Evaluation (requires GCP Vertex AI auth)
uv run adk eval app/ tests/eval/meeting_prep.evalset.json --config_file_path tests/eval/test_config.json --print_detailed_results
```

### 4. Validate Terraform & Deploy to GCP

```bash
# Validate Terraform syntax without provisioning paid resources
cd deployment/terraform/single-project
terraform init -backend=false
terraform validate

# Deploy to Vertex AI Agent Engine / Agent Runtime
gcloud config set project <YOUR_GCP_PROJECT_ID>
agents-cli deploy
```

---

## Demo Video

- **YouTube Walkthrough (3–5 min, English):** _Add public YouTube URL here after recording._
