import uuid
import datetime
from sqlalchemy import Column, String, Integer, DateTime, Boolean
from backend.database.base import Base


class User(Base):
    """
    SQLAlchemy model representing user authentication.
    Stores email, password hash, and user metadata.
    """
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    email = Column(String, nullable=False, unique=True, index=True)
    password_hash = Column(String, nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    last_login = Column(DateTime, nullable=True)


class Document(Base):
    """
    SQLAlchemy model representing document metadata.
    Decoupled from actual vector storage, keeping tracking of file locations,
    ingestion status, and uploader identities.
    """
    __tablename__ = "documents"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    original_filename = Column(String, nullable=False)
    stored_filename = Column(String, nullable=False, unique=True)
    uploaded_by = Column(String, nullable=False)  # Map to Supabase user sub
    uploaded_at = Column(DateTime, default=datetime.datetime.utcnow)
    status = Column(String, default="processing")  # status values: processing, completed, failed
    total_pages = Column(Integer, default=0)
    chunk_count = Column(Integer, default=0)
