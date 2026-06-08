# DocuBot — Full Project Build Prompt

Build a production-ready **PDF Q&A chatbot** called **DocuBot** using RAG (Retrieval-Augmented Generation) with a fully local LLM (no OpenAI, no external API calls). The user uploads a PDF, it gets chunked and embedded into a vector store, and then they can chat with it. Every conversation is persisted to PostgreSQL.

---

## Project Overview

| Item | Value |
|---|---|
| Project name | DocuBot |
| Purpose | Upload a PDF and ask questions about it using a local LLM |
| LLM | Ollama — `phi3` model (local, free, private) |
| Embeddings | Ollama — `nomic-embed-text` model (local) |
| Vector store | ChromaDB (local, persisted to disk) |
| Backend | FastAPI (Python) |
| Database | PostgreSQL — stores chat history per session |
| Frontend | Streamlit — chat UI |
| Monitoring | Prometheus metrics via `prometheus-fastapi-instrumentator` |

---

## Architecture

```
User
 │
 ▼
Streamlit UI  (ui/streamlit_app.py)  ← port 8501
 │  HTTP REST calls
 ▼
FastAPI Backend  (app/main.py)       ← port 8000
 ├── POST /upload    → saves PDF, ingests into ChromaDB
 ├── POST /query     → RAG query, saves Q&A to PostgreSQL
 └── GET  /history   → returns session chat history from PostgreSQL
 │
 ├── ChromaDB  (chroma_db/ on disk)   ← one collection per doc_id
 ├── PostgreSQL  (chat_history table) ← chat history, cleaned after 30 days
 └── Ollama  (localhost:11434)        ← phi3 (LLM) + nomic-embed-text (embeddings)
```

**RAG Flow:**
1. PDF uploaded → PyMuPDF loads it → `RecursiveCharacterTextSplitter` chunks it (500 chars, 50 overlap)
2. Each chunk embedded with `nomic-embed-text` via Ollama → stored in ChromaDB under a UUID collection name (the `doc_id`)
3. User asks a question → top-5 similar chunks retrieved from ChromaDB → stuffed into a prompt → `phi3` via Ollama answers using only those chunks
4. Answer + source snippets returned; Q&A pair persisted to PostgreSQL

---

## Prerequisites / External Services

Before running, the developer must have:

1. **Ollama** installed and running at `http://localhost:11434`
   - Pull models: `ollama pull phi3` and `ollama pull nomic-embed-text`
2. **PostgreSQL** running locally
   - Create DB: `createdb docubot`
   - Create user: `createuser docubot` with password `docubot`
   - Or set env var `DATABASE_URL=postgresql://user:pass@host:5432/dbname`
3. **Python 3.10+**

---

## Project File Structure

```
docubot/
├── app/
│   ├── __init__.py        (empty)
│   ├── db.py              (SQLAlchemy engine, session, Base, cleanup)
│   ├── models.py          (SQLAlchemy ChatHistory table + Pydantic schemas)
│   ├── rag.py             (PDF ingestion + RAG query logic)
│   └── main.py            (FastAPI app, routes)
├── ui/
│   └── streamlit_app.py   (Streamlit chat UI)
├── data/
│   └── .gitkeep           (PDFs saved here at runtime, gitignored)
├── chroma_db/
│   └── .gitkeep           (ChromaDB vector files saved here, gitignored)
├── requirements.txt
└── .gitignore
```

---

## Complete Source Code

### `requirements.txt`

```
fastapi
uvicorn
langchain
langchain-community
langchain-ollama
pymupdf
chromadb
sqlalchemy
psycopg2-binary
streamlit
python-multipart
pydantic
pytest
prometheus-fastapi-instrumentator
```

---

### `app/__init__.py`

```python
# empty
```

---

### `app/db.py`

```python
import os
from datetime import datetime, timedelta
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://docubot:docubot@localhost:5432/docubot"
)

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    Base.metadata.create_all(bind=engine)


def cleanup_old_sessions():
    from app.models import ChatHistory
    cutoff = datetime.utcnow() - timedelta(days=30)
    db = SessionLocal()
    try:
        db.query(ChatHistory).filter(ChatHistory.created_at < cutoff).delete()
        db.commit()
    finally:
        db.close()
```

---

### `app/models.py`

```python
import uuid
from datetime import datetime
from typing import List

from sqlalchemy import Column, String, Text, DateTime
from sqlalchemy.dialects.postgresql import UUID
from pydantic import BaseModel

from app.db import Base


# --- SQLAlchemy table ---

class ChatHistory(Base):
    __tablename__ = "chat_history"

    id         = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(String, index=True, nullable=False)
    doc_id     = Column(String, nullable=False)
    question   = Column(Text, nullable=False)
    answer     = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


# --- Pydantic schemas ---

class UploadResponse(BaseModel):
    doc_id: str
    chunks_stored: int


class QueryRequest(BaseModel):
    doc_id: str
    question: str
    session_id: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]


class HistoryItem(BaseModel):
    question: str
    answer: str
    created_at: datetime

    model_config = {"from_attributes": True}


class HistoryResponse(BaseModel):
    history: List[HistoryItem]
```

---

### `app/rag.py`

```python
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import Chroma

CHROMA_PATH = "chroma_db"

embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"
)


def ingest_pdf(pdf_path: str, doc_id: str) -> int:
    loader = PyMuPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=doc_id,
        persist_directory=CHROMA_PATH
    )

    return len(chunks)


def query_rag(doc_id: str, question: str) -> dict:
    vectorstore = Chroma(
        collection_name=doc_id,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH
    )

    source_docs = vectorstore.similarity_search(question, k=5)

    context = "\n\n".join(doc.page_content for doc in source_docs)

    prompt = (
        "Answer the question using ONLY the context below.\n"
        "If the answer is not in the context, say 'Not found in document.'\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    llm = OllamaLLM(model="phi3", base_url="http://localhost:11434", num_predict=512)
    answer = llm.invoke(prompt)

    return {
        "answer": answer,
        "sources": [doc.page_content[:200] for doc in source_docs]
    }
```

---

### `app/main.py`

```python
import os
import uuid
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from prometheus_fastapi_instrumentator import Instrumentator

from app.db import get_db, init_db, cleanup_old_sessions
from app.models import (
    ChatHistory, UploadResponse, QueryRequest,
    QueryResponse, HistoryResponse, HistoryItem
)
from app.rag import ingest_pdf, query_rag

DATA_DIR = "data"


def run_daily_cleanup():
    while True:
        time.sleep(86400)
        cleanup_old_sessions()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    thread = threading.Thread(target=run_daily_cleanup, daemon=True)
    thread.start()
    yield


app = FastAPI(title="DocuBot", lifespan=lifespan)

Instrumentator().instrument(app).expose(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...), db: Session = Depends(get_db)):
    doc_id = str(uuid.uuid4())
    pdf_path = os.path.join(DATA_DIR, f"{doc_id}.pdf")

    os.makedirs(DATA_DIR, exist_ok=True)

    with open(pdf_path, "wb") as f:
        content = await file.read()
        f.write(content)

    chunks_stored = ingest_pdf(pdf_path, doc_id)

    return UploadResponse(doc_id=doc_id, chunks_stored=chunks_stored)


@app.post("/query", response_model=QueryResponse)
def query_document(request: QueryRequest, db: Session = Depends(get_db)):
    result = query_rag(request.doc_id, request.question)

    db.add(ChatHistory(
        session_id=request.session_id,
        doc_id=request.doc_id,
        question=request.question,
        answer=result["answer"]
    ))
    db.commit()

    return QueryResponse(answer=result["answer"], sources=result["sources"])


@app.get("/history", response_model=HistoryResponse)
def get_history(session_id: str, db: Session = Depends(get_db)):
    records = (
        db.query(ChatHistory)
        .filter(ChatHistory.session_id == session_id)
        .order_by(ChatHistory.created_at.desc())
        .all()
    )
    return HistoryResponse(history=[HistoryItem.model_validate(r) for r in records])
```

---

### `ui/streamlit_app.py`

```python
import uuid
import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="DocuBot", page_icon="📄", layout="wide")
st.title("DocuBot — Ask Your PDF")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "doc_id" not in st.session_state:
    st.session_state.doc_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# --- Sidebar: upload + history ---
with st.sidebar:
    st.header("Upload a PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file and st.session_state.doc_id is None:
        with st.spinner("Processing PDF..."):
            response = requests.post(
                f"{API_URL}/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            )
        if response.status_code == 200:
            data = response.json()
            st.session_state.doc_id = data["doc_id"]
            st.success(f"Ready! {data['chunks_stored']} chunks stored.")
        else:
            st.error("Upload failed. Check the server.")

    st.divider()
    st.header("Chat History")
    if st.session_state.doc_id:
        hist = requests.get(
            f"{API_URL}/history",
            params={"session_id": st.session_state.session_id}
        )
        if hist.status_code == 200:
            items = hist.json()["history"]
            if not items:
                st.caption("No history yet.")
            for item in items:
                short_q = item["question"][:55] + "..." if len(item["question"]) > 55 else item["question"]
                with st.expander(short_q):
                    st.markdown(f"**A:** {item['answer']}")


# --- Main chat area ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state.doc_id is None:
    st.info("Upload a PDF in the sidebar to start chatting.")
else:
    if question := st.chat_input("Ask a question about your document..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = requests.post(
                    f"{API_URL}/query",
                    json={
                        "doc_id": st.session_state.doc_id,
                        "question": question,
                        "session_id": st.session_state.session_id
                    }
                )
            if response.status_code == 200:
                data = response.json()
                answer = data["answer"]
                st.markdown(answer)

                with st.expander("Sources"):
                    for i, src in enumerate(data["sources"], 1):
                        st.markdown(f"**Chunk {i}:** {src}")

                st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                st.error("Query failed. Check the server.")
```

---

### `.gitignore`

```
# Python virtual environment
env/
venv/
.venv/

# Python bytecode
__pycache__/
*.pyc
*.pyo

# ChromaDB vector files (large, regenerated from PDF)
chroma_db/*
!chroma_db/.gitkeep

# Uploaded PDFs (user data, not code)
data/*
!data/.gitkeep

# Environment variables (secrets)
.env

# OS files
.DS_Store

# pytest cache
.pytest_cache/

# IDE
.vscode/
.idea/
```

---

### `data/.gitkeep` and `chroma_db/.gitkeep`

Both are empty files — they exist only to preserve the empty directories in git.

---

## How to Run

### 1. Install dependencies
```bash
python -m venv env
source env/bin/activate
pip install -r requirements.txt
```

### 2. Start Ollama and pull models
```bash
ollama serve                        # starts at localhost:11434
ollama pull phi3
ollama pull nomic-embed-text
```

### 3. Set up PostgreSQL
```bash
createuser -P docubot               # password: docubot
createdb -O docubot docubot
```

### 4. Start the FastAPI backend
```bash
uvicorn app.main:app --reload --port 8000
```

### 5. Start the Streamlit frontend
```bash
streamlit run ui/streamlit_app.py
```

Open http://localhost:8501 — upload a PDF in the sidebar, then chat with it.

---

## Key Design Decisions

- **One ChromaDB collection per document** — `doc_id` (UUID) is used as the collection name, so multiple PDFs don't pollute each other's vector space.
- **Session-scoped chat history** — each browser session gets a fresh UUID (`session_id`). History is fetched live from PostgreSQL on every sidebar render.
- **30-day auto-cleanup** — a daemon thread runs `cleanup_old_sessions()` every 24 hours, deleting `chat_history` rows older than 30 days.
- **Prometheus metrics** — `Instrumentator().instrument(app).expose(app)` auto-exposes `/metrics` for scraping; no manual metric definitions needed.
- **Strict RAG prompt** — the LLM is instructed to answer using ONLY the retrieved context and say "Not found in document." if the answer isn't there — prevents hallucination outside the PDF.
- **Source snippets** — the API returns the first 200 chars of each retrieved chunk alongside the answer, shown in a Streamlit expander.
- **CORS wildcard** — `allow_origins=["*"]` is intentional for local dev; tighten for production.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql://docubot:docubot@localhost:5432/docubot` | PostgreSQL connection string |

---

## API Reference

### `POST /upload`
Upload a PDF file.
- **Body:** `multipart/form-data` with field `file`
- **Response:** `{ "doc_id": "<uuid>", "chunks_stored": <int> }`

### `POST /query`
Ask a question about an uploaded document.
- **Body:** `{ "doc_id": "<uuid>", "question": "<string>", "session_id": "<uuid>" }`
- **Response:** `{ "answer": "<string>", "sources": ["<chunk snippet>", ...] }`

### `GET /history?session_id=<uuid>`
Fetch chat history for a session (newest first).
- **Response:** `{ "history": [{ "question": "...", "answer": "...", "created_at": "..." }] }`

### `GET /metrics`
Prometheus metrics endpoint (auto-exposed by `prometheus-fastapi-instrumentator`).
