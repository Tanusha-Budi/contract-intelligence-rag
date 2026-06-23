from typing import Optional, Literal

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import Document, DocumentChunk
from app.services.ingestion import extract_text_by_page, chunk_pages, chunk_by_sections, SUPPORTED_EXTENSIONS
from app.services.embeddings import embed_texts
from app.services.retrieval import retrieve_chunks
from app.services.hybrid_retrieval import retrieve_chunks_hybrid
from app.services.document_router import route_query
from app.services.llm import answer_question
from app.core.config import settings

router = APIRouter()


# ── Schemas ───────────────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    document_id: int
    filename: str
    total_chunks: int
    total_pages: int


class SourceChunk(BaseModel):
    document_name: str
    page_number: Optional[int]
    content: str


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    type: Literal["answer"] = "answer"
    answer: str
    sources: list[SourceChunk]


class ClarificationResponse(BaseModel):
    type: Literal["clarification"] = "clarification"
    question: str
    options: list[str]


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    ext = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    file_bytes = await file.read()
    pages = extract_text_by_page(file_bytes, filename=file.filename)

    if not pages:
        raise HTTPException(status_code=422, detail="No extractable text found in PDF.")

    # Pass raw text for .txt files so section headers (with newlines) are preserved
    raw_text = file_bytes.decode("utf-8", errors="replace") if ext == ".txt" else None
    chunks = chunk_by_sections(pages, max_words=settings.chunk_size, raw_text=raw_text)


    doc = Document(filename=file.filename, total_pages=len(pages))
    db.add(doc)
    db.flush()  # resolve doc.id before bulk insert

    texts = [c.content for c in chunks]
    embeddings = embed_texts(texts)

    db_chunks = [
        DocumentChunk(
            document_id=doc.id,
            document_name=file.filename,
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            content=c.content,
            embedding=emb,
        )
        for c, emb in zip(chunks, embeddings)
    ]
    db.bulk_save_objects(db_chunks)
    db.commit()

    return UploadResponse(
        document_id=doc.id,
        filename=file.filename,
        total_chunks=len(chunks),
        total_pages=len(pages),
    )


@router.post("/ask")
async def ask_question(
    body: QuestionRequest,
    db: Session = Depends(get_db),
):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Get all available document names
    all_docs = [d.filename for d in db.query(Document).all()]
    if not all_docs:
        raise HTTPException(status_code=404, detail="No documents indexed yet. Upload a document first.")

    # Step 1: Route query to the right document(s)
    route_type, matched_docs = route_query(body.question, all_docs)

    # Step 2: If ambiguous, ask user to clarify
    if route_type == "ambiguous":
        return ClarificationResponse(
            question="Which contract are you referring to? Please select one:",
            options=all_docs,
        )

    # Step 3: Retrieve with document filter for clear/cross queries
    chunks = retrieve_chunks_hybrid(
        body.question,
        db,
        document_filter=matched_docs if matched_docs else None,
    )
    if not chunks:
        raise HTTPException(status_code=404, detail="No relevant chunks found.")

    answer = answer_question(body.question, chunks)

    return AnswerResponse(
        answer=answer,
        sources=[
            SourceChunk(
                document_name=c.document_name,
                page_number=c.page_number,
                content=c.content,
            )
            for c in chunks
        ],
    )


@router.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(Document.created_at.desc()).all()
    return [
        {
            "id": d.id,
            "filename": d.filename,
            "total_pages": d.total_pages,
            "created_at": str(d.created_at),
        }
        for d in docs
    ]


@router.delete("/documents/{document_id}")
def delete_document(document_id: int, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).delete()
    db.delete(doc)
    db.commit()

    return {"detail": f"Document '{doc.filename}' and all its chunks deleted."}
