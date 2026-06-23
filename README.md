# Portfolio Co-Pilot

RAG-powered Q&A for AMC and SEBI factsheets. Upload PDFs, ask questions, get cited answers.

## Stack

- **Backend** — FastAPI + SQLAlchemy
- **Vector DB** — PostgreSQL + pgvector
- **Embeddings** — `all-MiniLM-L6-v2` (sentence-transformers)
- **LLM** — Claude Sonnet (Anthropic API)
- **Frontend** — React + Vite (JavaScript)

## Project structure

```
portfolio-copilot/
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app + CORS + lifespan (DB init)
│   │   ├── api/routes.py      # /upload, /ask, /documents endpoints
│   │   ├── core/config.py     # pydantic-settings (.env reader)
│   │   ├── db/
│   │   │   ├── models.py      # Document + DocumentChunk ORM models
│   │   │   └── database.py    # engine, session, init_db()
│   │   └── services/
│   │       ├── ingestion.py   # PDF text extraction + chunking
│   │       ├── embeddings.py  # sentence-transformers wrapper
│   │       ├── retrieval.py   # pgvector similarity search
│   │       └── llm.py         # Claude API call + prompt
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── api/client.js         # fetch wrappers for all endpoints
│   │   ├── components/
│   │   │   ├── FileUpload.jsx    # drag-and-drop PDF uploader
│   │   │   ├── ChatInterface.jsx # chat history + input form
│   │   │   ├── SourceCard.jsx    # collapsible source chunk card
│   │   │   └── DocumentList.jsx  # sidebar list of indexed docs
│   │   ├── App.jsx
│   │   └── index.css
│   ├── Dockerfile
│   ├── nginx.conf
│   └── vite.config.js
├── requirements.txt
├── docker-compose.yml
└── README.md
```

## Local setup

### Prerequisites

- Python 3.11+
- Node 20+
- PostgreSQL 15+ with the `pgvector` extension

### 1. PostgreSQL + pgvector

```bash
# macOS (Homebrew)
brew install postgresql pgvector

# Enable extension in your database
psql -U postgres -c "CREATE DATABASE portfolio_copilot;"
psql -U postgres -d portfolio_copilot -c "CREATE EXTENSION vector;"
```

Or use the Docker-only DB (no need to install locally):

```bash
docker compose up db -d
```

### 2. Backend

```bash
cd portfolio-copilot

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Create .env
cp backend/.env.example backend/.env
# Edit backend/.env — fill in DATABASE_URL and ANTHROPIC_API_KEY

cd backend
uvicorn app.main:app --reload --port 8000
```

The server auto-creates the `documents` and `document_chunks` tables on first start.

### 3. Frontend

```bash
cd frontend
npm install
npm run dev          # starts at http://localhost:5173
```

Vite proxies `/api/*` → `http://localhost:8000` so no CORS config is needed in dev.

## API reference

**`POST /api/upload`**
Upload a PDF file. Returns `document_id`, total chunks, and total pages.

**`POST /api/ask`**
Body: `{ "question": "..." }`
Returns the answer text plus the top-5 retrieved source chunks with document name and page number.

**`GET /api/documents`**
Returns a list of all indexed documents.

### Example

```bash
# Upload
curl -X POST http://localhost:8000/api/upload \
  -F "file=@hdfc_flexicap_factsheet.pdf"

# Ask
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the expense ratio?"}'
```

## Docker (all services)

```bash
# Copy and fill in your Anthropic key
cp backend/.env.example backend/.env

ANTHROPIC_API_KEY=sk-ant-... docker compose up --build
```

Frontend → http://localhost:5173  
Backend → http://localhost:8000/docs
