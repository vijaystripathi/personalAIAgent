# evaluations/run_evals.py
from __future__ import annotations

import os
import sys
import json
import asyncio as _asyncio
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Any, Callable, List, Tuple

# Force a stable default loop policy early
_asyncio.set_event_loop_policy(_asyncio.DefaultEventLoopPolicy())

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import LLMJudge as _IGNORE  # ensure evaluator import happens after loop policy

# Import your agents after loop policy is set
from agents.synthesizer import run as synthesizer_run
from agents.librarian_agent import run as librarian_run
from agents.researcher import run as researcher_run

MODEL_GOOGLE_GEMINI = "google-gla:gemini-2.5-flash"

# ---- Your dataset builder (unchanged) ----
def build_second_brain_dataset() -> Dataset[str, str, Any]:
    from pydantic_evals.evaluators import LLMJudge
    return Dataset[str, str, Any](
        cases=[
            Case(
                name="reimbursement_limit",
                inputs="What is the annual reimbursement limit for home office equipment?",
                evaluators=(LLMJudge(
                    rubric="Answer must correctly state the reimbursement limit and avoid unsupported claims.",
                    model=MODEL_GOOGLE_GEMINI, include_input=True
                ),),
            ),
            Case(
                name="travel_policy",
                inputs="What are the travel expense reimbursement rules?",
                evaluators=(LLMJudge(
                    rubric="Answer should correctly explain the policy for travel expenses and approval requirements.",
                    model=MODEL_GOOGLE_GEMINI, include_input=True
                ),),
            ),
            Case(
                name="remote_work",
                inputs="What ergonomic furniture purchases are covered under remote work policy?",
                evaluators=(LLMJudge(
                    rubric="Answer should mention eligible furniture items and required approvals.",
                    model=MODEL_GOOGLE_GEMINI, include_input=True
                ),),
            ),
            Case(
                name="vacation_days",
                inputs="How many paid vacation days do full-time employees get?",
                evaluators=(LLMJudge(
                    rubric="Answer should specify the exact PTO days and any rollover rules.",
                    model=MODEL_GOOGLE_GEMINI, include_input=True
                ),),
            ),
        ],
        evaluators=[  # global rubric
            LLMJudge(
                rubric="Answers should be concise, factually grounded, and directly address the user's question.",
                model=MODEL_GOOGLE_GEMINI, include_input=True
            ),
        ],
    )

# ---- Pipelines (unchanged) ----
def baseline_fn(query: str) -> str:
    return synthesizer_run(query, context_blocks=[])

def rag_fn(query: str) -> str:
    answer, _ = librarian_run(query)
    return answer

def multi_agent_fn(query: str) -> str:
    research = researcher_run(query)
    answer, _ = librarian_run(query)
    return synthesizer_run(query, context_blocks=[research, answer])

# ---- Subprocess evaluation helpers ----

@dataclass
class CaseResult:
    name: str
    ok: bool
    error: str | None

def _eval_one_case_worker(fn_source: str, case: Case, globals_json: str) -> str:
    """
    Child process entry: rebuild fn from name, build a single-case Dataset,
    run evaluate_sync with max_concurrency=1, and return a JSON string result.
    """
    # Ensure a fresh default loop in the child
    import asyncio
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())

    # Optionally rehydrate any env (e.g., GOOGLE_API_KEY) from parent if needed
    # Not required if parent already exported to environment.

    # Re-import lazily here to keep the child isolated
    from pydantic_evals import Dataset

    # Recover the function object by name
    g = {}
    g.update(json.loads(globals_json))  # not strictly necessary; placeholder if you want to pass config
    # Map from name to actual function
    fns = {
        "baseline_fn": baseline_fn,
        "rag_fn": rag_fn,
        "multi_agent_fn": multi_agent_fn,
    }
    fn = fns[fn_source]

    ds = Dataset[str, str, Any](
        cases=[case],
        evaluators=[]  # per-case evaluators already attached to the Case
    )

    try:
        report = ds.evaluate_sync(fn, max_concurrency=1)
        # success if no evaluator failures
        ok = len(report.failures) == 0
        return json.dumps({"name": case.name, "ok": ok, "error": None})
    except Exception as e:
        return json.dumps({"name": case.name, "ok": False, "error": str(e)})

def run_suite(suite_name: str, fn_name: str) -> List[CaseResult]:
    ds = build_second_brain_dataset()
    cases: List[Case] = ds.cases  # type: ignore[attr-defined]

    results: List[CaseResult] = []
    ctx = get_context("spawn")  # spawn new process with fresh event loop each time

    print(f"\n=== {suite_name} ===")
    for case in cases:
        with ctx.Pool(1) as pool:
            payload = pool.apply(
                _eval_one_case_worker,
                (fn_name, case, json.dumps({})),
            )
        data = json.loads(payload)
        results.append(CaseResult(name=data["name"], ok=data["ok"], error=data["error"]))
        status = "✔" if data["ok"] else "✗"
        if data["error"]:
            print(f"{status} {case.name}  —  {data['error']}")
        else:
            print(f"{status} {case.name}")

    # Summary
    passed = sum(1 for r in results if r.ok)
    total = len(results)
    print(f"\n{suite_name} summary: {passed}/{total} passed")
    return results

if __name__ == "__main__":
    # Ensure key is visible to this process (or export in shell before running)
    # Example run:
    #   GOOGLE_API_KEY="..." uv run python -m evaluations.run_evals2
    run_suite("BASELINE", "baseline_fn")
    run_suite("RAG", "rag_fn")
    run_suite("MULTI-AGENT", "multi_agent_fn")
    print("\nDone! Compare pass counts across suites.")
