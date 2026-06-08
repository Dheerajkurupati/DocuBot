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
