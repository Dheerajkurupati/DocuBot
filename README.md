# DocuBot — Ask Your PDF

A production-ready PDF Q&A chatbot powered by RAG (Retrieval-Augmented Generation). Upload any PDF and chat with it in plain English. Every conversation is persisted to PostgreSQL and shown in the sidebar.

---

## Table of Contents

- [What Is DocuBot?](#what-is-docubot)
- [Key Terms Explained](#key-terms-explained)
- [Architecture](#architecture)
- [RAG Workflow (Step by Step)](#rag-workflow-step-by-step)
- [Phase History](#phase-history)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [How to Run](#how-to-run)
- [Environment Variables](#environment-variables)
- [API Reference](#api-reference)
- [Key Design Decisions](#key-design-decisions)

---

## What Is DocuBot?

DocuBot lets you upload a PDF file and ask natural-language questions about its content. Instead of searching the internet or using a model's training data, it **only answers from what is in your document** — making answers grounded and verifiable.

---

## Key Terms Explained

### RAG — Retrieval-Augmented Generation
A technique that enhances an LLM's answers by first **retrieving** relevant pieces of text from a knowledge base, then feeding those pieces as context into the LLM's prompt. The LLM is told to answer *only* from that context, which prevents hallucination and keeps answers tied to your documents.

### LLM — Large Language Model
A neural network trained on massive text corpora that can generate human-like text. DocuBot uses **Llama 3.3 70B** (served via Groq) as its LLM — it reads the retrieved context and writes the answer.

### Embeddings
A way to turn text into a list of numbers (a vector) that captures the *meaning* of the text. Two sentences that mean the same thing will have similar vectors even if they use different words. DocuBot uses **nomic-embed-text-v1** from HuggingFace to embed every chunk of the PDF and every user question.

### Vector Store / ChromaDB
A database that stores embeddings and lets you search by meaning (not by keyword). When you ask a question, its embedding is compared against all chunk embeddings to find the most semantically similar passages. DocuBot uses **ChromaDB** persisted to disk in `chroma_db/`.

### Chunking
PDFs are too long to fit in a prompt. They are split into small overlapping pieces called **chunks** (500 characters each, 50-character overlap). Each chunk is embedded and stored separately. The overlap ensures that sentences split across chunk boundaries are still represented.

### Similarity Search
Given a question embedding, ChromaDB returns the **top-5 most similar chunks** using cosine similarity. These chunks become the "context" fed to the LLM.

### Session ID
A UUID generated once per browser session. It ties all Q&A pairs from one chat to a single identity so chat history can be retrieved per user.

### Doc ID
A UUID generated when a PDF is uploaded. It is used as the ChromaDB collection name, keeping each document's vectors isolated from every other document.

### SQLAlchemy ORM
A Python library that maps database tables to Python classes. The `ChatHistory` class represents the `chat_history` PostgreSQL table without writing raw SQL.

### Pydantic Schemas
Data validation models used by FastAPI to validate incoming request bodies and serialize outgoing responses. `QueryRequest`, `QueryResponse`, `UploadResponse`, etc. are all Pydantic models.

### Prometheus Metrics
An open-source monitoring system. `prometheus-fastapi-instrumentator` automatically exposes request counts, latencies, and error rates at `/metrics` — ready for Prometheus to scrape.

---

## Architecture

```
User
 │
 ▼
Streamlit UI  (ui/streamlit_app.py)       ← port 8501
 │  HTTP REST calls
 ▼
FastAPI Backend  (app/main.py)            ← port 8000
 ├── POST /upload   → saves PDF, chunks + embeds → ChromaDB
 ├── POST /query    → RAG query, saves Q&A → PostgreSQL
 └── GET  /history  → returns session history from PostgreSQL
 │
 ├── ChromaDB  (chroma_db/ on disk)       ← one collection per doc_id
 ├── PostgreSQL  (chat_history table)     ← persists Q&A, purged after 30 days
 ├── HuggingFace Embeddings               ← nomic-embed-text-v1 (local inference)
 └── Groq API                             ← llama-3.3-70b-versatile (cloud inference)
```

---
Groq based repo is brached and in main branch ollama model is present 
and whole project need to be deployed by devops methode,so it is in developing phase

## RAG Workflow (Step by Step)

### Upload Phase
1. User uploads a PDF via the Streamlit sidebar.
2. FastAPI saves the file to `data/<doc_id>.pdf`.
3. **PyMuPDF** (`PyMuPDFLoader`) reads every page of the PDF into `Document` objects.
4. **`RecursiveCharacterTextSplitter`** splits documents into chunks of 500 characters with 50-character overlap.
5. **HuggingFace `nomic-embed-text-v1`** converts each chunk into a 768-dimension vector.
6. All chunk vectors are stored in **ChromaDB** under a collection named after the `doc_id`.
7. The API returns `{ doc_id, chunks_stored }` to the UI.

### Query Phase
1. User types a question in the chat input.
2. FastAPI receives `{ doc_id, question, session_id }`.
3. The question is embedded using the same HuggingFace model.
4. ChromaDB performs **similarity search** and returns the top-5 most relevant chunks.
5. The chunks are assembled into a context block and injected into a strict prompt:
   ```
   Answer the question using ONLY the context below.
   If the answer is not in the context, say 'Not found in document.'
   Context: <retrieved chunks>
   Question: <user question>
   Answer:
   ```
6. **Groq** (llama-3.3-70b-versatile) generates the answer.
7. The Q&A pair is saved to **PostgreSQL** `chat_history` table.
8. Answer + source chunk snippets are returned to the UI.

---

## Phase History

### Phase 1 — Local LLM with Ollama (`4bbabf8`)
The original design ran **fully locally** with no external API calls:

| Component | Tool |
|-----------|------|
| LLM | Ollama — `phi3` model (localhost:11434) |
| Embeddings | Ollama — `nomic-embed-text` (localhost:11434) |
| Requirement | Ollama installed and running locally |

**Tradeoff:** Fully private, no API costs, but slower (runs on local CPU/GPU) and requires Ollama to be installed.

### Phase 2 — Groq LLM + HuggingFace Embeddings (`27842df`) ← Current
Replaced Ollama with cloud/local hybrid:

| Component | Tool |
|-----------|------|
| LLM | **Groq** API — `llama-3.3-70b-versatile` (cloud, very fast) |
| Embeddings | **HuggingFace** — `nomic-ai/nomic-embed-text-v1` (local inference) |
| Requirement | `GROQ_API_KEY` in `.env` |

**Tradeoff:** Groq inference is extremely fast (hundreds of tokens/second). HuggingFace embeddings still run locally — no embedding API cost. Requires a free Groq API key.

**What changed in code:**
- `langchain-ollama` → `langchain-groq` + `langchain-huggingface`
- `OllamaLLM` → `ChatGroq(model="llama-3.3-70b-versatile")`
- `OllamaEmbeddings` → `HuggingFaceEmbeddings(model_name="nomic-ai/nomic-embed-text-v1")`

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|------------|---------|
| Frontend | Streamlit | Chat UI — PDF upload, chat, history sidebar |
| Backend | FastAPI | REST API — upload, query, history endpoints |
| LLM | Groq (llama-3.3-70b-versatile) | Generates answers from retrieved context |
| Embeddings | HuggingFace nomic-embed-text-v1 | Converts text to semantic vectors |
| Vector Store | ChromaDB | Stores and searches chunk embeddings |
| PDF Parsing | PyMuPDF | Extracts text from PDF pages |
| Text Splitting | LangChain RecursiveCharacterTextSplitter | Chunks long documents |
| RAG Orchestration | LangChain | Wires loader → splitter → vectorstore → LLM |
| Database | PostgreSQL + SQLAlchemy | Persists chat history per session |
| Monitoring | Prometheus + prometheus-fastapi-instrumentator | Exposes `/metrics` |
| Config | python-dotenv | Loads `.env` into environment |

---

## Project Structure

```
docubot/
├── app/
│   ├── __init__.py          empty package marker
│   ├── db.py                SQLAlchemy engine, session factory, init_db, cleanup
│   ├── models.py            ChatHistory ORM table + Pydantic request/response schemas
│   ├── rag.py               PDF ingestion pipeline + RAG query logic
│   └── main.py              FastAPI app, route handlers, startup lifespan
├── ui/
│   └── streamlit_app.py     Streamlit chat interface
├── data/
│   └── .gitkeep             Uploaded PDFs saved here at runtime (gitignored)
├── chroma_db/
│   └── .gitkeep             ChromaDB vector files saved here (gitignored)
├── k8s/                     Kubernetes manifests (deployment configs)
├── tests/                   Test suite
├── requirements.txt         Python dependencies
├── .env                     API keys and secrets (never committed)
├── .gitignore
└── README.md
```

---

## Prerequisites

- Python 3.10 or higher
- A free [Groq API key](https://console.groq.com) — sign up and generate one
- PostgreSQL running locally (or via Docker)

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/Dheerajkurupati/DocuBot.git
cd DocuBot
```

### 2. Create and activate a virtual environment

```bash
python -m venv env
source env/bin/activate        # macOS / Linux
env\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
DATABASE_URL=postgresql://docubot:docubot@localhost:5432/docubot
```

Get your Groq API key for free at https://console.groq.com.

### 5. Start PostgreSQL

**Option A — Docker (recommended, no installation needed):**
```bash
docker run -d \
  --name docubot-postgres \
  -e POSTGRES_USER=docubot \
  -e POSTGRES_PASSWORD=docubot \
  -e POSTGRES_DB=docubot \
  -p 5432:5432 \
  postgres:15-alpine
```

**Option B — Local PostgreSQL (if already installed):**
```bash
createuser -P docubot        # enter password: docubot
createdb -O docubot docubot
```

### 6. Start the FastAPI backend

```bash
uvicorn app.main:app --reload --port 8000
```

The API is now running at http://localhost:8000.
Interactive docs at http://localhost:8000/docs.

### 7. Start the Streamlit frontend

Open a second terminal (with the virtualenv activated):

```bash
streamlit run ui/streamlit_app.py
```

Open http://localhost:8501 in your browser.

### 8. Use DocuBot

1. In the left sidebar, click **Browse files** and upload a PDF.
2. Wait for the "Ready! N chunks stored." confirmation.
3. Type a question in the chat input at the bottom.
4. The answer and source snippets will appear in the chat area.
5. Past questions for this session appear in the **Chat History** sidebar section.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(required)* | Your Groq API key for LLM inference |
| `DATABASE_URL` | `postgresql://docubot:docubot@localhost:5432/docubot` | PostgreSQL connection string |

---

## API Reference

All endpoints are served at `http://localhost:8000`.

### `POST /upload`
Upload a PDF to be ingested into the vector store.

**Request:** `multipart/form-data`
- `file` — the PDF file

**Response:**
```json
{ "doc_id": "550e8400-e29b-41d4-a716-446655440000", "chunks_stored": 142 }
```

---

### `POST /query`
Ask a question about an uploaded document.

**Request body:**
```json
{
  "doc_id": "550e8400-e29b-41d4-a716-446655440000",
  "question": "What are the main findings?",
  "session_id": "a3bb189e-8bf9-3888-9912-ace4e6543002"
}
```

**Response:**
```json
{
  "answer": "The main findings are ...",
  "sources": ["chunk snippet 1...", "chunk snippet 2...", "..."]
}
```

---

### `GET /history?session_id=<uuid>`
Fetch all Q&A pairs for a session, newest first.

**Response:**
```json
{
  "history": [
    { "question": "...", "answer": "...", "created_at": "2026-06-09T10:30:00" }
  ]
}
```

---

### `GET /metrics`
Prometheus metrics endpoint — request counts, latency histograms, error rates.

---

## Key Design Decisions

**One ChromaDB collection per document** — `doc_id` (UUID) is the collection name. Multiple uploaded PDFs never pollute each other's vector space; queries are always scoped to one document.

**Session-scoped chat history** — `session_id` is a UUID generated on first Streamlit load. This gives each browser session its own isolated history without requiring user accounts.

**30-day auto-cleanup** — a background daemon thread calls `cleanup_old_sessions()` every 24 hours, deleting `chat_history` rows older than 30 days. This prevents the database from growing unbounded.

**Strict RAG prompt** — the LLM is explicitly told to answer using *only* the retrieved context and to respond "Not found in document." if the answer isn't there. This prevents the LLM from using its training knowledge and keeps answers grounded.

**HuggingFace embeddings run locally** — the embedding model (`nomic-embed-text-v1`) is downloaded once and runs on your machine. No data leaves your system during the embedding step; only the final prompt is sent to Groq.

**Source snippets returned** — the API returns the first 200 characters of each retrieved chunk alongside the answer. Shown in a Streamlit expander, this lets users verify where the answer came from.

**Prometheus metrics auto-wired** — `Instrumentator().instrument(app).expose(app)` requires zero configuration and exposes a standard `/metrics` endpoint usable with any Prometheus + Grafana setup.

**CORS wildcard** — `allow_origins=["*"]` is set intentionally for local development. For production, replace `"*"` with your frontend's actual origin.
