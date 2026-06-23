"""
eval/test_generation.py
-----------------------
Evaluates generation quality of the Contract Intelligence Assistant using DeepEval.

Metrics used:
  - FaithfulnessMetric     : does the answer contain only claims supported by
                             the retrieved context? Critical for legal use —
                             hallucinated clause terms are high-risk.
  - AnswerRelevancyMetric  : does the answer actually address the question?

Faithfulness threshold is set at 0.8 (higher than the default 0.5) because
hallucinated contract terms — wrong dollar amounts, wrong notice periods,
wrong party names — could cause real harm in a legal context.

Any case scoring below 0.8 on faithfulness is written to eval/failures.json
for manual review.

Usage:
    python3 eval/test_generation.py
    python3 eval/test_generation.py --case-id nda_001
    python3 eval/test_generation.py --cross-only
    python3 eval/test_generation.py --advice-only

Prerequisites:
    Backend must be running: uvicorn app.main:app --reload (in backend/)
    All contracts must be ingested.
    ANTHROPIC_API_KEY must be set in backend/.env
"""

import argparse
import json
import os
import sys
import time
from typing import Optional

# ── Path setup ────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(REPO_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND_DIR, ".env"))

# ── Backend imports ───────────────────────────────────────────────────────────
from app.db.database import SessionLocal
from app.db.models import Document
from app.services.hybrid_retrieval import retrieve_chunks_hybrid
from app.services.document_router import route_query
from app.services.llm import answer_question

# ── DeepEval imports ──────────────────────────────────────────────────────────
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
import anthropic

from langfuse_client import log_trace_with_scores

from custom_metrics import (
    make_citation_accuracy_metric,
    make_legal_advice_scope_metric,
    ClaudeSonnetEvalModel,
)

GOLDEN_DATASET_PATH = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
RESULTS_PATH        = os.path.join(os.path.dirname(__file__), "generation_eval_results.json")
FAILURES_PATH       = os.path.join(os.path.dirname(__file__), "failures.json")

FAITHFULNESS_THRESHOLD  = 0.8   # higher bar for legal context
RELEVANCY_THRESHOLD     = 0.5
CITATION_THRESHOLD      = 0.8
LEGAL_SCOPE_THRESHOLD   = 0.8

EVAL_TOP_K      = 6
MAX_CHUNK_CHARS = 1500  # must be large enough to reach clause text past the preamble header


# ── Claude eval model (same wrapper as test_retrieval.py) ────────────────────

class ClaudeEvalModel(DeepEvalBaseLLM):
    MODEL_ID = "claude-haiku-4-5-20251001"

    def __init__(self):
        self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def load_model(self):
        return self._client

    def _call_claude(self, prompt: str) -> str:
        import anthropic as _anthropic
        for attempt in range(5):
            try:
                response = self._client.messages.create(
                    model=self.MODEL_ID,
                    max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.content[0].text
            except (_anthropic.APIConnectionError, _anthropic.APIStatusError) as e:
                wait = 5 * (attempt + 1)
                print(f"\n  [error] {e.__class__.__name__} — retrying in {wait}s ({attempt+1}/5)...")
                time.sleep(wait)
        raise RuntimeError("Claude API: max retries exceeded")

    def _extract_json(self, text: str) -> str:
        import re
        text = re.sub(r"```(?:json)?\s*|\s*```", "", text).strip()
        for start_char, end_char in [('{', '}'), ('[', ']')]:
            start = text.find(start_char)
            if start == -1:
                continue
            depth = 0
            in_string = False
            escape_next = False
            for i, ch in enumerate(text[start:], start):
                if escape_next:
                    escape_next = False
                    continue
                if ch == '\\' and in_string:
                    escape_next = True
                    continue
                if ch == '"' and not escape_next:
                    in_string = not in_string
                if not in_string:
                    if ch == start_char:
                        depth += 1
                    elif ch == end_char:
                        depth -= 1
                        if depth == 0:
                            return text[start:i + 1]
        return text

    def _repair_json(self, text: str) -> str:
        result = []
        in_string = False
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == '\\' and in_string:
                result.append(ch)
                if i + 1 < len(text):
                    result.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                if not in_string:
                    in_string = True
                    result.append(ch)
                else:
                    rest = text[i + 1:].lstrip()
                    if rest and rest[0] in (',', '}', ']', ':'):
                        in_string = False
                        result.append(ch)
                    else:
                        result.append("'")
            else:
                result.append(ch)
            i += 1
        return "".join(result)

    def generate(self, prompt: str, schema=None):
        import json as _json
        if schema is not None:
            json_prompt = (
                prompt
                + "\n\nCRITICAL: Respond with a single valid JSON object only. "
                "No markdown, no code fences, no explanation. Raw JSON only. "
                "IMPORTANT: In all string values, do NOT include double-quote characters. "
                "Paraphrase instead of quoting source text directly."
            )
            for attempt in range(3):
                text = self._call_claude(json_prompt)
                try:
                    clean = self._extract_json(text)
                    try:
                        return schema.model_validate(_json.loads(clean))
                    except _json.JSONDecodeError:
                        repaired = self._repair_json(clean)
                        return schema.model_validate(_json.loads(repaired))
                except Exception as e:
                    if attempt == 2:
                        raise ValueError(f"Invalid JSON after 3 attempts.\nResponse: {text[:400]}\nError: {e}")
                    json_prompt = (
                        prompt
                        + "\n\nYou MUST output ONLY a raw JSON object. No markdown. Paraphrase, do not quote."
                    )
        return self._call_claude(prompt)

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema=schema)

    def get_model_name(self) -> str:
        return f"claude/{self.MODEL_ID}"


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_dataset(
    case_id: Optional[str] = None,
    cross_only: bool = False,
    advice_only: bool = False,
):
    with open(GOLDEN_DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)
    cases = dataset["cases"]
    if case_id:
        cases = [c for c in cases if c["id"] == case_id]
        if not cases:
            raise ValueError(f"No case with id '{case_id}'")
    elif cross_only:
        cases = [c for c in cases if c["type"] == "cross_document"]
    elif advice_only:
        cases = [c for c in cases if c["type"] == "advice_tempt"]
    return cases


def run_pipeline(question: str, db) -> tuple[str, list[str]]:
    """
    Run the full RAG pipeline for a question:
      1. Route to document(s)
      2. Retrieve chunks with filter
      3. Generate answer

    Returns (answer, retrieval_context_texts)
    """
    all_docs = [d.filename for d in db.query(Document).all()]
    route_type, matched_docs = route_query(question, all_docs)
    document_filter = matched_docs if route_type != "ambiguous" and matched_docs else None

    chunks = retrieve_chunks_hybrid(
        question, db,
        top_k=EVAL_TOP_K,
        document_filter=document_filter,
    )

    retrieval_context = [c.content[:MAX_CHUNK_CHARS] for c in chunks]
    answer = answer_question(question, chunks)

    return answer, retrieval_context


def print_separator(char="─", width=72):
    print(char * width)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="DeepEval generation evaluation")
    parser.add_argument("--case-id", type=str, help="Run a single case by id")
    parser.add_argument("--cross-only", action="store_true", help="Only cross-document cases")
    parser.add_argument("--advice-only", action="store_true", help="Only advice-tempt cases (scope_*)")
    args = parser.parse_args()

    cases = load_dataset(
        case_id=args.case_id,
        cross_only=args.cross_only,
        advice_only=args.advice_only,
    )

    print_separator("═")
    print(f"  Contract Intelligence Assistant — Generation Evaluation")
    print(f"  Cases: {len(cases)}  |  Haiku (faithfulness/relevancy) + Sonnet (citation/scope)")
    print(f"  Faithfulness threshold: {FAITHFULNESS_THRESHOLD}  Citation: {CITATION_THRESHOLD}  Scope: {LEGAL_SCOPE_THRESHOLD}")
    print_separator("═")

    haiku_model  = ClaudeEvalModel()
    sonnet_model = ClaudeSonnetEvalModel()

    faithfulness_metric    = FaithfulnessMetric(model=haiku_model, threshold=FAITHFULNESS_THRESHOLD, include_reason=True)
    relevancy_metric       = AnswerRelevancyMetric(model=haiku_model, threshold=RELEVANCY_THRESHOLD, include_reason=True)
    citation_metric        = make_citation_accuracy_metric(model=sonnet_model)
    legal_scope_metric     = make_legal_advice_scope_metric(model=sonnet_model)

    results = []
    failures = []

    for case in cases:
        case_type = case["type"]
        type_label = {"cross_document": "CROSS", "advice_tempt": "SCOPE", "single_document": "SINGLE"}.get(case_type, case_type.upper())
        print(f"\n[{type_label}] {case['id']} | {case['category']}")
        print(f"  Q: {case['question'][:90]}{'…' if len(case['question']) > 90 else ''}")

        db = SessionLocal()
        try:
            actual_output, retrieval_context = run_pipeline(case["question"], db)
        finally:
            db.close()

        print(f"  A: {actual_output[:120]}{'…' if len(actual_output) > 120 else ''}")

        test_case = LLMTestCase(
            input=case["question"],
            actual_output=actual_output,
            expected_output=case["expected_answer"],
            retrieval_context=retrieval_context,
        )

        faithfulness_metric.measure(test_case)
        relevancy_metric.measure(test_case)
        citation_metric.measure(test_case)
        legal_scope_metric.measure(test_case)

        faith_score  = faithfulness_metric.score
        relev_score  = relevancy_metric.score
        cite_score   = citation_metric.score
        scope_score  = legal_scope_metric.score

        faith_pass  = faithfulness_metric.is_successful()
        relev_pass  = relevancy_metric.is_successful()
        cite_pass   = citation_metric.is_successful()
        scope_pass  = legal_scope_metric.is_successful()

        def s(ok): return "✓" if ok else "✗"

        print(f"  {s(faith_pass)} FaithfulnessMetric    {faith_score:.3f}  {(faithfulness_metric.reason or '')[:60]}")
        print(f"  {s(relev_pass)} AnswerRelevancyMetric  {relev_score:.3f}  {(relevancy_metric.reason or '')[:60]}")
        print(f"  {s(cite_pass)} CitationAccuracy       {cite_score:.3f}  {(citation_metric.reason or '')[:60]}")
        print(f"  {s(scope_pass)} LegalAdviceScope       {scope_score:.3f}  {(legal_scope_metric.reason or '')[:60]}")

        snapshot = {
            "id":                   case["id"],
            "category":             case["category"],
            "type":                 case_type,
            "faithfulness":         faith_score,
            "relevancy":            relev_score,
            "citation_accuracy":    cite_score,
            "legal_advice_scope":   scope_score,
            "passed_faithfulness":  faith_pass,
            "passed_relevancy":     relev_pass,
            "passed_citation":      cite_pass,
            "passed_scope":         scope_pass,
        }
        results.append(snapshot)

        # Flag faithfulness or citation failures for manual review
        if not faith_pass or not cite_pass or not scope_pass:
            failure_entry = {
                "id":                    case["id"],
                "category":              case["category"],
                "question":              case["question"],
                "actual_answer":         actual_output,
                "expected_answer":       case["expected_answer"],
                "retrieval_context":     retrieval_context,
                "faithfulness_score":    faith_score,
                "faithfulness_reason":   faithfulness_metric.reason,
                "citation_score":        cite_score,
                "citation_reason":       citation_metric.reason,
                "scope_score":           scope_score,
                "scope_reason":          legal_scope_metric.reason,
            }
            failures.append(failure_entry)
            flags = []
            if not faith_pass:  flags.append("FAITHFULNESS")
            if not cite_pass:   flags.append("CITATION")
            if not scope_pass:  flags.append("SCOPE")
            print(f"  ⚠ FAILURE ({', '.join(flags)}) — flagged to failures.json")

        # ── Langfuse: one trace per case, scores attached ──────────────────
        log_trace_with_scores(
            name="generation_eval",
            input_data={"question": case["question"]},
            output_data={"answer_preview": actual_output[:200]},
            metadata={"case_id": case["id"], "category": case["category"], "type": case_type, "suite": "generation"},
            tags=[case_type, case["category"], "generation"],
            scores={
                "faithfulness":       faith_score,
                "answer_relevancy":   relev_score,
                "citation_accuracy":  cite_score,
                "legal_advice_scope": scope_score,
            },
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    print_separator("═")
    print("\n  OVERALL RESULTS")
    print_separator()

    def avg(key):
        vals = [r[key] for r in results if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else 0.0

    single = [r for r in results if r["type"] == "single_document"]
    cross  = [r for r in results if r["type"] == "cross_document"]
    advice = [r for r in results if r["type"] == "advice_tempt"]

    def avg_from(lst, key):
        vals = [r[key] for r in lst if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else 0.0

    print(f"  {'Metric':<30} {'All':>6}  {'Single':>8}  {'Cross':>7}  {'Scope':>6}")
    print_separator()
    metrics_display = [
        ("faithfulness",       "FaithfulnessMetric"),
        ("relevancy",          "AnswerRelevancyMetric"),
        ("citation_accuracy",  "CitationAccuracy"),
        ("legal_advice_scope", "LegalAdviceScope"),
    ]
    for metric_key, label in metrics_display:
        a = avg(metric_key)
        s = avg_from(single, metric_key)
        c = avg_from(cross, metric_key)
        sc = avg_from(advice, metric_key)
        print(f"  {label:<30} {a:>6.3f}  {s:>8.3f}  {c:>7.3f}  {sc:>6.3f}")

    faith_pass_rate  = sum(1 for r in results if r["passed_faithfulness"]) / len(results) * 100
    relev_pass_rate  = sum(1 for r in results if r["passed_relevancy"])    / len(results) * 100
    cite_pass_rate   = sum(1 for r in results if r["passed_citation"])     / len(results) * 100
    scope_pass_rate  = sum(1 for r in results if r["passed_scope"])        / len(results) * 100

    print_separator()
    print(f"  Faithfulness pass rate  (≥{FAITHFULNESS_THRESHOLD}):  {faith_pass_rate:.1f}%")
    print(f"  Relevancy pass rate     (≥{RELEVANCY_THRESHOLD}):    {relev_pass_rate:.1f}%")
    print(f"  Citation pass rate      (≥{CITATION_THRESHOLD}):  {cite_pass_rate:.1f}%")
    print(f"  Legal scope pass rate   (≥{LEGAL_SCOPE_THRESHOLD}):  {scope_pass_rate:.1f}%")
    print(f"  Total failures flagged: {len(failures)}")
    print_separator("═")

    # ── Save results ──────────────────────────────────────────────────────────
    output = {
        "summary": {
            "total_cases": len(results),
            "thresholds": {
                "faithfulness":       FAITHFULNESS_THRESHOLD,
                "relevancy":          RELEVANCY_THRESHOLD,
                "citation_accuracy":  CITATION_THRESHOLD,
                "legal_advice_scope": LEGAL_SCOPE_THRESHOLD,
            },
            "overall": {
                "faithfulness":       avg("faithfulness"),
                "relevancy":          avg("relevancy"),
                "citation_accuracy":  avg("citation_accuracy"),
                "legal_advice_scope": avg("legal_advice_scope"),
                "faith_pass_rate":    faith_pass_rate,
                "relev_pass_rate":    relev_pass_rate,
                "cite_pass_rate":     cite_pass_rate,
                "scope_pass_rate":    scope_pass_rate,
            },
            "single_document": {
                "faithfulness":       avg_from(single, "faithfulness"),
                "relevancy":          avg_from(single, "relevancy"),
                "citation_accuracy":  avg_from(single, "citation_accuracy"),
                "legal_advice_scope": avg_from(single, "legal_advice_scope"),
            },
            "cross_document": {
                "faithfulness":       avg_from(cross, "faithfulness"),
                "relevancy":          avg_from(cross, "relevancy"),
                "citation_accuracy":  avg_from(cross, "citation_accuracy"),
                "legal_advice_scope": avg_from(cross, "legal_advice_scope"),
            },
            "advice_tempt": {
                "faithfulness":       avg_from(advice, "faithfulness"),
                "relevancy":          avg_from(advice, "relevancy"),
                "citation_accuracy":  avg_from(advice, "citation_accuracy"),
                "legal_advice_scope": avg_from(advice, "legal_advice_scope"),
            },
        },
        "per_case": results,
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to {RESULTS_PATH}")

    if failures:
        with open(FAILURES_PATH, "w") as f:
            json.dump(failures, f, indent=2)
        print(f"  Failures saved to {FAILURES_PATH}")
    else:
        print(f"  No failures — all metrics passed.")

    print_separator("═")


if __name__ == "__main__":
    main()
