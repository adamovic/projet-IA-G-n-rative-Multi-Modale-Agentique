"""
MaintiDoc - SQLAlchemy ORM Models
Master table of indexed documents. Passages, tables and images live in the
PGVector tables managed by LlamaIndex (see ingestion/indexer.py).
"""

from datetime import datetime

from sqlalchemy import JSON, Column, DateTime, Integer, String, Text
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class Document(Base):
    """Master document model with SHA-256 idempotency hash."""

    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    file_hash = Column(String(64), unique=True, nullable=False, index=True)
    file_path = Column(Text, nullable=False)
    total_pages = Column(Integer, nullable=False, default=1)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
    doc_metadata = Column(JSON, default=dict)

    def __repr__(self) -> str:
        return f"<Document id={self.id} filename='{self.filename}' pages={self.total_pages}>"
