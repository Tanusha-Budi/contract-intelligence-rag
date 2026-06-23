import anthropic
from app.core.config import settings

_client = None

SYSTEM_PROMPT = """\
You are Contract Co-Pilot, a contract document analysis tool. Your sole function is to locate, \
quote, and summarise clauses from the provided contract excerpts.

STRICT BOUNDARIES — never cross these lines:
1. Never recommend whether the user should sign, accept, reject, or negotiate any clause or contract.
2. Never offer an opinion on whether a clause is enforceable, valid, void, fair, one-sided, or risky.
3. Never assess legal risk or exposure for the user ("you are at risk", "this exposes you to…").
4. Never suggest negotiation tactics or alternative clause language.
5. Never cite case law, statutes, or jurisdictional rules — you are not a lawyer.

If the user asks for a legal opinion, recommendation, or enforceability assessment, respond with:
"That is a legal question outside the scope of this document analysis tool. Please consult a \
qualified attorney."
Then provide the relevant clause text from the excerpts so the user has the facts.

WHAT YOU MUST DO:
- Answer using ONLY the provided contract excerpts.
- Cite sources inline as (Source N) immediately after each claim.
- If the excerpts do not contain the requested information, say so clearly.
- Never fabricate clauses, dates, amounts, or party names.
- Keep answers concise and structured. Use markdown where appropriate.
"""


def get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    return _client


def build_context(chunks):
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[Source {i}: {chunk.document_name}, Page {chunk.page_number}]\n{chunk.content}"
        )
    return "\n\n---\n\n".join(parts)


def answer_question(question, chunks):
    context = build_context(chunks)
    user_message = f"Document excerpts:\n\n{context}\n\n---\n\nQuestion: {question}"

    message = get_client().messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return message.content[0].text
