import os
import uuid
import threading
import time
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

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
