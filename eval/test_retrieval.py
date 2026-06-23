"""
eval/test_retrieval.py
----------------------
Evaluates retrieval quality of the Contract Intelligence Assistant using DeepEval.

Metrics used (all RAG-specific):
  - ContextualPrecisionMetric  : of the retrieved chunks, how many are actually relevant?
  - ContextualRecallMetric     : does the retrieved context cover the expected answer?
  - ContextualRelevancyMetric  : how relevant is the retrieved context to the question?

The evaluation model is claude-haiku-4-5-20251001 via Anthropic API.

Usage:
    # From the repo root, with backend .env loaded:
    python eval/test_retrieval.py

    # Run only cross-document cases:
    python eval/test_retrieval.py --cross-only

    # Run a single case by id:
    python eval/test_retrieval.py --case-id nda_003

Prerequisites:
    pip install -r requirements.txt
    Backend DATABASE_URL and ANTHROPIC_API_KEY must be set in backend/.env.
    Documents in data/sample_contracts/ must already be uploaded and indexed.
"""

import argparse
import json
import os
import sys
import time
from typing import Optional

# ── Path setup so backend app is importable ───────────────────────────────────
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(REPO_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)

# Load .env before importing settings-dependent modules
from dotenv import load_dotenv
load_dotenv(os.path.join(BACKEND_DIR, ".env"))

# ── Backend imports ───────────────────────────────────────────────────────────
from app.db.database import SessionLocal, init_db
from app.db.models import Document, DocumentChunk
from app.services.hybrid_retrieval import retrieve_chunks_hybrid
from app.services.document_router import route_query
from app.services.embeddings import embed_query
from sqlalchemy import cast
from pgvector.sqlalchemy import Vector

# ── Langfuse ─────────────────────────────────────────────────────────────────
from langfuse_client import log_trace_with_scores

# ── DeepEval imports ──────────────────────────────────────────────────────────
from deepeval import evaluate
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
import anthropic

GOLDEN_DATASET_PATH = os.path.join(os.path.dirname(__file__), "golden_dataset.json")


# ── Claude evaluation model for DeepEval ─────────────────────────────────────

class ClaudeEvalModel(DeepEvalBaseLLM):
    """Wraps Claude claude-haiku-4-5-20251001 as a DeepEval-compatible eval model."""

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
                print(f"\n  [connection error] {e.__class__.__name__} — retrying in {wait}s ({attempt+1}/5) ...")
                time.sleep(wait)
        raise RuntimeError("Claude API: max retries exceeded after connection errors")

    def _extract_json(self, text: str) -> str:
        """Extract the first complete JSON object or array from Claude's response."""
        import re
        # Strip markdown code fences
        text = re.sub(r"```(?:json)?\s*|\s*```", "", text).strip()

        # Find the outermost { ... } or [ ... ] block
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
        """
        Fix the most common JSON corruption: unescaped double quotes inside
        string values. Claude sometimes copies contract text verbatim into the
        'reason' field, including its own double-quotes (e.g. ("Disclosing Party")),
        which breaks json.loads.

        Strategy: walk the string character by character tracking whether we are
        inside a JSON string. Any " that is not a valid string delimiter or already
        escaped gets replaced with a smart-quote so it no longer confuses the parser.
        """
        result = []
        in_string = False
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == '\\' and in_string:
                # Pass through escape sequences unchanged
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
                    # Check if the next non-space character is a JSON structural
                    # character (: , } ]) — if so this is a legitimate closing quote
                    rest = text[i + 1:].lstrip()
                    if rest and rest[0] in (',', '}', ']', ':'):
                        in_string = False
                        result.append(ch)
                    else:
                        # Unescaped quote inside a string value — replace with apostrophe
                        result.append("'")
            else:
                result.append(ch)
            i += 1
        return "".join(result)

    def generate(self, prompt: str, schema=None):
        import json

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
                    # First try parsing as-is
                    try:
                        return schema.model_validate(json.loads(clean))
                    except json.JSONDecodeError:
                        # Repair unescaped quotes then retry
                        repaired = self._repair_json(clean)
                        return schema.model_validate(json.loads(repaired))
                except Exception as e:
                    if attempt == 2:
                        raise ValueError(
                            f"Claude returned invalid JSON after 3 attempts.\n"
                            f"Last response: {text[:400]}\nError: {e}"
                        )
                    json_prompt = (
                        prompt
                        + "\n\nYou MUST output ONLY a raw JSON object starting with {{ and ending with }}. "
                        "No markdown. No quotes from source documents in string values — paraphrase only."
                    )

        return self._call_claude(prompt)

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema=schema)

    def get_model_name(self) -> str:
        return f"claude/{self.MODEL_ID}"


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_dataset(case_id: Optional[str] = None, cross_only: bool = False):
    with open(GOLDEN_DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    cases = dataset["cases"]

    if case_id:
        cases = [c for c in cases if c["id"] == case_id]
        if not cases:
            raise ValueError(f"No case found with id '{case_id}'")
    elif cross_only:
        cases = [c for c in cases if c["type"] == "cross_document"]

    return cases


MAX_CHUNK_CHARS = 600   # truncate chunks to keep prompts reasonable
EVAL_TOP_K      = 6    # enough candidates for hybrid search to surface the right contract

def get_retrieved_texts(question: str, db) -> list[str]:
    """Run router + hybrid retrieval and return truncated chunk content strings."""
    all_docs = [d.filename for d in db.query(Document).all()]
    route_type, matched_docs = route_query(question, all_docs)

    # Use matched docs as filter for clear/cross, no filter for ambiguous
    document_filter = matched_docs if route_type != "ambiguous" and matched_docs else None

    chunks = retrieve_chunks_hybrid(
        question, db,
        top_k=EVAL_TOP_K,
        document_filter=document_filter,
    )
    return [chunk.content[:MAX_CHUNK_CHARS] for chunk in chunks]


def get_expected_context_texts(case: dict, db) -> list[str]:
    """
    For each expected clause label, find the closest matching chunk from the
    correct source document(s) in pgvector and return its actual text.

    This replaces hand-written labels like "Section 3 – Term and Duration of
    Confidentiality" with the real paragraph text stored in the database, so
    DeepEval's recall metric can do a proper text-to-text comparison.

    Strategy per clause label:
      1. Embed the clause label (e.g. "Section 6.1 – Cap") as a query vector.
      2. Search DocumentChunk filtered to only the relevant source document(s).
      3. Take the top-1 closest chunk — that's the actual text of that clause.
    """
    source_docs = case["source_document"]
    if isinstance(source_docs, str):
        source_docs = [source_docs]

    clause_labels = case["expected_source_chunks"]
    if isinstance(clause_labels, str):
        clause_labels = [clause_labels]

    expected_texts = []

    for label in clause_labels:
        label_embedding = embed_query(label)

        # Search only within the document(s) that should contain this clause.
        # For cross-doc cases each label maps to one contract; we search all
        # source docs together and take the single closest match.
        result = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_name.in_(source_docs))
            .order_by(
                DocumentChunk.embedding.op("<->")(cast(label_embedding, Vector(384)))
            )
            .first()
        )

        if result:
            expected_texts.append(result.content)
        else:
            # Fallback: keep the label itself so the test case still runs
            expected_texts.append(label)

    return expected_texts


def build_test_case(case: dict, retrieved_texts: list[str], expected_texts: list[str]) -> LLMTestCase:
    """
    Map golden dataset fields onto DeepEval's LLMTestCase:
      input             ← question
      actual_output     ← expected_answer (we evaluate retrieval, not generation)
      expected_output   ← expected_answer
      retrieval_context ← texts of chunks our system actually retrieved (live)
      context           ← actual text of the expected clauses looked up from DB
    """
    return LLMTestCase(
        input=case["question"],
        actual_output=case["expected_answer"],
        expected_output=case["expected_answer"],
        retrieval_context=retrieved_texts,
        context=expected_texts,
    )


def print_separator(char="─", width=72):
    print(char * width)


def print_case_result(case: dict, test_case: LLMTestCase, metrics: list):
    tag = "[CROSS-DOC]" if case["type"] == "cross_document" else "[SINGLE]   "
    print(f"\n{tag} {case['id']} | {case['category']}")
    print(f"  Q : {case['question'][:90]}{'…' if len(case['question']) > 90 else ''}")
    print(f"  Chunks retrieved : {len(test_case.retrieval_context)}")
    for m in metrics:
        score = getattr(m, "score", None)
        reason = getattr(m, "reason", "")
        status = "✓" if m.is_successful() else "✗"
        print(f"  {status} {m.__class__.__name__:<35} {score:.3f}  {reason[:60] if reason else ''}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="DeepEval retrieval evaluation")
    parser.add_argument("--cross-only", action="store_true", help="Only run cross-document cases")
    parser.add_argument("--case-id", type=str, help="Run a single case by id")
    args = parser.parse_args()

    cases = load_dataset(case_id=args.case_id, cross_only=args.cross_only)

    print_separator("═")
    print(f"  Contract Intelligence Assistant — Retrieval Evaluation")
    print(f"  Cases: {len(cases)}  |  Model: claude-haiku-4-5-20251001 (Anthropic)")
    print_separator("═")

    # Initialise evaluation model and metrics
    eval_model = ClaudeEvalModel()

    precision_metric  = ContextualPrecisionMetric(model=eval_model,  threshold=0.5, include_reason=True)
    recall_metric     = ContextualRecallMetric(model=eval_model,     threshold=0.5, include_reason=True)
    relevancy_metric  = ContextualRelevancyMetric(model=eval_model,  threshold=0.5, include_reason=True)
    all_metrics       = [precision_metric, recall_metric, relevancy_metric]

    single_results = []
    cross_results  = []

    for case in cases:
        # Fresh session per case — avoids dropped connection across long Claude API calls
        db = SessionLocal()
        try:
            retrieved_texts = get_retrieved_texts(case["question"], db)
            expected_texts  = get_expected_context_texts(case, db)
        finally:
            db.close()

        test_case = build_test_case(case, retrieved_texts, expected_texts)

        precision_metric.measure(test_case)
        recall_metric.measure(test_case)
        relevancy_metric.measure(test_case)

        snapshot = {
            "id":        case["id"],
            "category":  case["category"],
            "type":      case["type"],
            "precision": precision_metric.score,
            "recall":    recall_metric.score,
            "relevancy": relevancy_metric.score,
        }

        if case["type"] == "cross_document":
            cross_results.append(snapshot)
        else:
            single_results.append(snapshot)

        print_case_result(case, test_case, all_metrics)

        # ── Langfuse: one trace per case, scores attached ──────────────────
        log_trace_with_scores(
            name="retrieval_eval",
            input_data={"question": case["question"]},
            output_data={"retrieved_chunks": len(test_case.retrieval_context)},
            metadata={"case_id": case["id"], "category": case["category"], "type": case["type"], "suite": "retrieval"},
            tags=[case["type"], case["category"], "retrieval"],
            scores={
                "contextual_precision": precision_metric.score,
                "contextual_recall":    recall_metric.score,
                "contextual_relevancy": relevancy_metric.score,
            },
        )

    # ── Summary ───────────────────────────────────────────────────────────────

    all_results = single_results + cross_results

    def avg(results, key):
        vals = [r[key] for r in results if r[key] is not None]
        return sum(vals) / len(vals) if vals else 0.0

    print_separator("═")
    print("\n  OVERALL RESULTS")
    print_separator()
    print(f"  {'Metric':<35} {'All':>7}  {'Single':>7}  {'Cross':>7}")
    print_separator()
    for key, label in [
        ("precision",  "ContextualPrecision"),
        ("recall",     "ContextualRecall"),
        ("relevancy",  "ContextualRelevancy"),
    ]:
        a = avg(all_results,    key)
        s = avg(single_results, key)
        c = avg(cross_results,  key)
        print(f"  {label:<35} {a:>7.3f}  {s:>7.3f}  {c:>7.3f}")
    print_separator()

    # ── Cross-document deep-dive ───────────────────────────────────────────────
    if cross_results:
        print("\n  CROSS-DOCUMENT CASES BREAKDOWN")
        print_separator()
        print(f"  {'ID':<12} {'Category':<20} {'Prec':>6}  {'Recall':>6}  {'Relev':>6}")
        print_separator()
        for r in cross_results:
            print(
                f"  {r['id']:<12} {r['category']:<20} "
                f"{r['precision']:>6.3f}  {r['recall']:>6.3f}  {r['relevancy']:>6.3f}"
            )
        print_separator()
        print(
            f"\n  NOTE: Cross-document cases require the retriever to surface chunks from "
            f"multiple source contracts simultaneously. Lower scores here indicate the "
            f"top-k limit ({5} chunks) is insufficient for multi-contract comparison, "
            f"not a prompt or generation problem."
        )

    # ── Category breakdown ─────────────────────────────────────────────────────
    print("\n  RESULTS BY CATEGORY")
    print_separator()
    print(f"  {'Category':<25} {'N':>4}  {'Prec':>6}  {'Recall':>6}  {'Relev':>6}")
    print_separator()

    categories = sorted(set(r["category"] for r in all_results))
    for cat in categories:
        cat_results = [r for r in all_results if r["category"] == cat]
        print(
            f"  {cat:<25} {len(cat_results):>4}  "
            f"{avg(cat_results, 'precision'):>6.3f}  "
            f"{avg(cat_results, 'recall'):>6.3f}  "
            f"{avg(cat_results, 'relevancy'):>6.3f}"
        )
    print_separator("═")

    # Save results to JSON for further analysis
    output_path = os.path.join(os.path.dirname(__file__), "retrieval_eval_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": {
                    "total_cases": len(all_results),
                    "single_document_cases": len(single_results),
                    "cross_document_cases": len(cross_results),
                    "overall": {
                        "precision": avg(all_results, "precision"),
                        "recall": avg(all_results, "recall"),
                        "relevancy": avg(all_results, "relevancy"),
                    },
                    "single_document": {
                        "precision": avg(single_results, "precision"),
                        "recall": avg(single_results, "recall"),
                        "relevancy": avg(single_results, "relevancy"),
                    },
                    "cross_document": {
                        "precision": avg(cross_results, "precision"),
                        "recall": avg(cross_results, "recall"),
                        "relevancy": avg(cross_results, "relevancy"),
                    },
                },
                "per_case": all_results,
            },
            f,
            indent=2,
        )
    print(f"\n  Results saved to {output_path}")


if __name__ == "__main__":
    main()
