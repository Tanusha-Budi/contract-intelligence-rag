from sqlalchemy.orm import Session
from sqlalchemy import cast
from pgvector.sqlalchemy import Vector
from app.db.models import DocumentChunk
from app.services.embeddings import embed_query
from app.core.config import settings


def retrieve_chunks(query, db: Session):
    query_embedding = embed_query(query)

    results = (
        db.query(DocumentChunk)
        .order_by(DocumentChunk.embedding.op("<->")(cast(query_embedding, Vector(384))))
        .limit(settings.top_k)
        .all()
    )
    return results
