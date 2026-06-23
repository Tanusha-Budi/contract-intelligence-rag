"""
document_router.py
------------------
Uses Claude Haiku to extract which document(s) a query refers to.

Returns one of three outcomes:
  - ("clear", ["filename.txt"])         → single document identified
  - ("cross", ["file1.txt", "file2.txt"]) → multiple documents needed
  - ("ambiguous", [])                   → no document identifiable, ask user
"""

import json
import anthropic
from app.core.config import settings

_client = None

def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    return _client


_ROUTER_PROMPT = """\
You are a document routing assistant. Given a user query and a list of available
contract documents, identify which document(s) the query is about.

Rules:
- If the query clearly refers to one specific document, return that document.
- If the query compares or asks about multiple documents, return all relevant ones.
- If the query is generic and could apply to any document, return ambiguous.
- Match by company name, contract type, or any identifying detail in the query.

Respond with valid JSON only, no explanation:
{
  "type": "clear" | "cross" | "ambiguous",
  "documents": ["filename1.txt", "filename2.txt"]
}
"""


def route_query(query: str, available_documents: list[str]) -> tuple[str, list[str]]:
    """
    Returns (type, documents) where type is "clear", "cross", or "ambiguous".
    """
    doc_list = "\n".join(f"- {d}" for d in available_documents)
    user_message = f"Available documents:\n{doc_list}\n\nUser query: {query}"

    response = _get_client().messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        system=_ROUTER_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    text = response.content[0].text.strip()

    # Strip markdown fences if present
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    result = json.loads(text)
    return result["type"], result["documents"]
