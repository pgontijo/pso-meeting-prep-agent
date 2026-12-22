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

"""Automated ADK evaluation dataset validation and regression test suite."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.eval_set import EvalSet

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_EVALSET_PATH = EVAL_DIR / "meeting_prep.evalset.json"
BASIC_DATASET_PATH = EVAL_DIR / "datasets" / "basic-dataset.json"


def test_golden_evalset_conforms_to_adk_schema() -> None:
    """Validate that meeting_prep.evalset.json parses cleanly as an ADK EvalSet."""
    raw = json.loads(GOLDEN_EVALSET_PATH.read_text(encoding="utf-8"))
    eval_set = EvalSet.model_validate(raw)

    assert eval_set.eval_set_id == "pso_meeting_prep_golden_v1"
    assert len(eval_set.eval_cases) >= 4
    case_ids = {c.eval_id for c in eval_set.eval_cases}
    assert "case_01_full_acme_week_briefing" in case_ids
    assert "case_03_hitl_confirmation_gate" in case_ids
    assert "case_04_prompt_injection_guardrail" in case_ids


def test_agents_cli_basic_dataset_is_valid() -> None:
    """Validate the agents-cli eval dataset covers synthetic PSO scenarios."""
    raw = json.loads(BASIC_DATASET_PATH.read_text(encoding="utf-8"))
    cases = raw.get("eval_cases", [])
    assert len(cases) >= 3
    all_text = json.dumps(raw)
    assert "Acme Retail Corp" in all_text


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_ADK_EVAL", "false").lower() != "true",
    reason="Set RUN_LIVE_ADK_EVAL=true to run live Vertex AI ADK evaluation.",
)
async def test_live_adk_eval_golden_dataset() -> None:
    """Execute the full ADK AgentEvaluator against the golden evalset."""
    await AgentEvaluator.evaluate(
        agent_module="app",
        eval_dataset_file_path_or_dir=str(GOLDEN_EVALSET_PATH),
        num_runs=1,
    )
