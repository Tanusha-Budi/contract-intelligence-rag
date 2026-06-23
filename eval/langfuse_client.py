"""
eval/langfuse_client.py
-----------------------
Shared Langfuse v3 client for all eval scripts.
Reads credentials from backend/.env so there's one source of truth.
"""

import os
from dotenv import dotenv_values
from langfuse import Langfuse

_client = None


def get_langfuse() -> Langfuse:
    global _client
    if _client is None:
        env_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "backend", ".env",
        )
        vals = dotenv_values(env_path)
        _client = Langfuse(
            secret_key=vals["LANGFUSE_SECRET_KEY"],
            public_key=vals["LANGFUSE_PUBLIC_KEY"],
            host=vals.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"),
        )
    return _client


def log_trace_with_scores(
    name: str,
    input_data: dict,
    output_data: dict,
    metadata: dict,
    tags: list,
    scores: dict,
) -> str:
    """
    Create a trace in Langfuse v3 and attach scores to it.
    Returns the trace_id.
    """
    lf = get_langfuse()

    with lf.start_as_current_span(
        name=name,
        input=input_data,
        output=output_data,
        metadata=metadata,
    ) as span:
        trace_id = lf.get_current_trace_id()

    lf.flush()

    for score_name, value in scores.items():
        lf.create_score(
            trace_id=trace_id,
            name=score_name,
            value=float(value),
        )

    lf.flush()
    return trace_id
