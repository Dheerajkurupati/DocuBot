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
