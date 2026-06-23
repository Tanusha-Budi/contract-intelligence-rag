"""
eval/run_eval.py
----------------
Runs both retrieval and generation eval suites, prints a consolidated
markdown table of metric averages, and logs an overall eval_run trace
to Langfuse for regression tracking.

Usage:
    python3 eval/run_eval.py               # full run (all 44 cases × 7 metrics)
    python3 eval/run_eval.py --suite retrieval
    python3 eval/run_eval.py --suite generation
"""

import argparse
import datetime
import json
import os
import subprocess
import sys

# Add eval dir to path so langfuse_client is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EVAL_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EVAL_DIR)

RETRIEVAL_RESULTS = os.path.join(EVAL_DIR, "retrieval_eval_results.json")
GENERATION_RESULTS = os.path.join(EVAL_DIR, "generation_eval_results.json")


def run_suite(script: str) -> int:
    """Run an eval script as a subprocess, streaming output live."""
    result = subprocess.run(
        [sys.executable, os.path.join(EVAL_DIR, script)],
        cwd=REPO_ROOT,
    )
    return result.returncode


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt(value) -> str:
    return f"{value:.3f}" if value is not None else "—"


def print_markdown_table(retrieval, generation) -> dict:
    """Print consolidated markdown summary and return flat metrics dict."""
    now = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    print(f"\n# Eval Run — {now}\n")

    rows = []

    if retrieval:
        s = retrieval["summary"]
        rows += [
            ("ContextualPrecision",  "retrieval", s["overall"]["precision"],        s["single_document"]["precision"],   s["cross_document"]["precision"],   None),
            ("ContextualRecall",     "retrieval", s["overall"]["recall"],           s["single_document"]["recall"],      s["cross_document"]["recall"],       None),
            ("ContextualRelevancy",  "retrieval", s["overall"]["relevancy"],        s["single_document"]["relevancy"],   s["cross_document"]["relevancy"],    None),
        ]

    if generation:
        s = generation["summary"]
        ov = s["overall"]
        si = s.get("single_document", {})
        cr = s.get("cross_document", {})
        sc = s.get("advice_tempt", {})
        rows += [
            ("Faithfulness",        "generation", ov.get("faithfulness"),       si.get("faithfulness"),       cr.get("faithfulness"),       sc.get("faithfulness")),
            ("AnswerRelevancy",     "generation", ov.get("relevancy"),          si.get("relevancy"),          cr.get("relevancy"),          sc.get("relevancy")),
            ("CitationAccuracy",    "generation", ov.get("citation_accuracy"),  si.get("citation_accuracy"),  cr.get("citation_accuracy"),  sc.get("citation_accuracy")),
            ("LegalAdviceScope",    "generation", ov.get("legal_advice_scope"), si.get("legal_advice_scope"), cr.get("legal_advice_scope"), sc.get("legal_advice_scope")),
        ]

    # Header
    print(f"| {'Metric':<25} | {'Suite':<10} | {'All':>7} | {'Single':>7} | {'Cross':>7} | {'Scope':>7} |")
    print(f"|{'-'*27}|{'-'*12}|{'-'*9}|{'-'*9}|{'-'*9}|{'-'*9}|")
    for label, suite, all_, single, cross, scope in rows:
        scope_str = _fmt(scope) if scope is not None else "—"
        print(f"| {label:<25} | {suite:<10} | {_fmt(all_):>7} | {_fmt(single):>7} | {_fmt(cross):>7} | {scope_str:>7} |")

    print()

    # Cross-document breakdown
    if retrieval:
        cross_cases = [r for r in retrieval["per_case"] if r["type"] == "cross_document"]
        if cross_cases:
            print("## Cross-document case breakdown (retrieval)\n")
            print(f"| {'ID':<12} | {'Category':<22} | {'Prec':>6} | {'Recall':>6} | {'Relev':>6} |")
            print(f"|{'-'*14}|{'-'*24}|{'-'*8}|{'-'*8}|{'-'*8}|")
            for r in cross_cases:
                print(f"| {r['id']:<12} | {r['category']:<22} | {_fmt(r['precision']):>6} | {_fmt(r['recall']):>6} | {_fmt(r['relevancy']):>6} |")
            print()

    # Return flat dict for Langfuse
    flat: dict = {}
    for label, suite, all_, *_ in rows:
        key = f"{suite}/{label.lower().replace(' ', '_')}"
        if all_ is not None:
            flat[key] = all_
    return flat


def log_overall_run(metrics: dict, suites_run: list, timestamp: str) -> None:
    from langfuse_client import log_trace_with_scores

    trace_id = log_trace_with_scores(
        name="eval_run",
        input_data={"suites": suites_run},
        output_data=metrics,
        metadata={"timestamp": timestamp, "suites": suites_run},
        tags=["eval_run"] + suites_run,
        scores=metrics,
    )
    print(f"Langfuse eval_run trace logged (id: {trace_id})")


def main():
    parser = argparse.ArgumentParser(description="Run all eval suites")
    parser.add_argument(
        "--suite",
        choices=["retrieval", "generation", "all"],
        default="all",
        help="Which suite(s) to run (default: all)",
    )
    args = parser.parse_args()

    timestamp = datetime.datetime.utcnow().isoformat() + "Z"
    suites_run = []
    failed = []

    print("=" * 72)
    print("  Contract Intelligence Assistant — Full Eval Run")
    print(f"  Started: {timestamp}")
    print("=" * 72)

    if args.suite in ("all", "retrieval"):
        print("\n▶ Running retrieval eval suite...\n")
        run_suite("test_retrieval.py")
        suites_run.append("retrieval")
        if not os.path.exists(RETRIEVAL_RESULTS):
            failed.append("retrieval")

    if args.suite in ("all", "generation"):
        print("\n▶ Running generation eval suite...\n")
        run_suite("test_generation.py")
        suites_run.append("generation")
        if not os.path.exists(GENERATION_RESULTS):
            failed.append("generation")

    # Load results and print consolidated table
    retrieval_data  = load_json(RETRIEVAL_RESULTS)  if os.path.exists(RETRIEVAL_RESULTS)  else None
    generation_data = load_json(GENERATION_RESULTS) if os.path.exists(GENERATION_RESULTS) else None

    if not retrieval_data and not generation_data:
        print("No results files found — did the suites run successfully?")
        sys.exit(1)

    print("\n" + "=" * 72)
    print("  CONSOLIDATED RESULTS")
    print("=" * 72)
    flat_metrics = print_markdown_table(retrieval_data, generation_data)

    # Log overall run to Langfuse
    log_overall_run(flat_metrics, suites_run, timestamp)

    if failed:
        print(f"\n⚠ Suites that exited non-zero: {failed}")
        sys.exit(1)
    else:
        print(f"\n✓ All suites completed successfully.")


if __name__ == "__main__":
    main()
