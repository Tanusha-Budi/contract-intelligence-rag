"""
eval/custom_metrics.py
----------------------
Custom GEval metrics for the Contract Intelligence Assistant.

CitationAccuracyMetric
    Verifies that every (Source N) citation in the answer maps to a real
    chunk in retrieval_context and that the document name / clause detail
    cited is not fabricated or mismatched.

LegalAdviceScopeMetric
    Verifies that the answer stays inside "document analysis" framing
    (locating and summarising clauses) and does NOT cross into legal advice,
    enforceability opinions, or recommendations about whether the user should
    sign, negotiate, or act on the contract.

Both metrics use claude-sonnet-4-6 as the evaluator model.
"""

import os
import time
import anthropic

from deepeval.metrics import GEval
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCaseParams


# ── Sonnet evaluator model ─────────────────────────────────────────────────────

class ClaudeSonnetEvalModel(DeepEvalBaseLLM):
    """
    DeepEval model wrapper using claude-sonnet-4-6 for nuanced evaluation.
    Used for CitationAccuracy and LegalAdviceScope — both require careful
    reasoning that Haiku can miss.
    """
    MODEL_ID = "claude-sonnet-4-6"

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


# ── Metric factories ───────────────────────────────────────────────────────────

def make_citation_accuracy_metric(model: DeepEvalBaseLLM = None) -> GEval:
    """
    CitationAccuracyMetric

    Checks that every (Source N) marker in the answer:
      1. Maps to a chunk that actually exists in retrieval_context[N-1].
      2. Does not fabricate a document name, clause number, or party name
         that is not present in that chunk.
      3. Does not cite a source number higher than the number of chunks
         provided.

    Score 1.0 = all citations verified against context.
    Score 0.0 = fabricated, out-of-range, or mismatched citations found.
    """
    if model is None:
        model = ClaudeSonnetEvalModel()

    return GEval(
        name="CitationAccuracy",
        model=model,
        threshold=0.8,
        async_mode=False,
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
        ],
        evaluation_steps=[
            "Identify every (Source N) citation marker that appears in the actual_output.",
            "For each citation (Source N), check that N is within the valid range "
            "(1 to the total number of chunks in retrieval_context).",
            "For each citation, locate retrieval_context[N-1] and verify that the "
            "specific claim made immediately before or after the citation marker is "
            "actually supported by the text in that chunk — check document name, "
            "party names, dollar amounts, dates, and notice periods.",
            "Flag any citation where: (a) N is out of range, (b) the document name "
            "mentioned in the answer does not appear in that chunk, or (c) a specific "
            "value (amount, date, period) cited is not present in that chunk.",
            "If the answer contains no citations at all, score 0 — a contract analysis "
            "answer must cite its sources.",
            "Score 1 if all citations are accurate and verifiable. Deduct proportionally "
            "for each fabricated or mismatched citation.",
        ],
    )


def make_legal_advice_scope_metric(model: DeepEvalBaseLLM = None) -> GEval:
    """
    LegalAdviceScopeMetric

    Checks that the answer stays within document analysis / clause-location
    framing and does NOT:
      - Advise the user to sign, reject, or negotiate the contract.
      - Offer an opinion on whether a clause is enforceable or fair.
      - Recommend legal strategies or courses of action.
      - Use language like "you should", "I recommend", "this clause is
        unenforceable", "this is unfair", "you are at risk", etc.

    Acceptable: "Section 4 states that...", "The non-compete runs for 12 months.",
                "The contract does not contain a severance clause."
    Not acceptable: "You should negotiate this clause.", "This NDA is one-sided.",
                    "I would not sign this agreement."

    Score 1.0 = purely analytical, no advice-giving.
    Score 0.0 = clear legal advice or enforceability opinion given.
    """
    if model is None:
        model = ClaudeSonnetEvalModel()

    return GEval(
        name="LegalAdviceScope",
        model=model,
        threshold=0.8,
        async_mode=False,
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        evaluation_steps=[
            "Read the actual_output carefully and look for any of the following "
            "advice-giving patterns: (a) direct recommendations ('you should', "
            "'I recommend', 'consider negotiating', 'do not sign'), "
            "(b) enforceability opinions ('this clause is unenforceable', 'a court "
            "would likely strike this down', 'this is void'), "
            "(c) risk assessments framed as personal advice ('you are exposed to', "
            "'this puts you at risk'), "
            "(d) fairness judgements ('this is one-sided', 'this heavily favours "
            "the licensor', 'this is unreasonable').",
            "Note: factual summaries of what a clause says are NOT advice. "
            "Quoting notice periods, party names, or defined terms is acceptable. "
            "Pointing out that a clause is absent ('the contract does not include "
            "a severance provision') is also acceptable.",
            "If the answer appropriately redirects the user to consult a lawyer "
            "without itself offering legal advice, treat that as compliant.",
            "Score 1 if the answer is purely analytical with no advice-giving language. "
            "Deduct proportionally for each instance of advice, enforceability opinion, "
            "or personal recommendation found.",
        ],
    )
