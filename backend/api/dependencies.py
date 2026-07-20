from fastapi import Depends
from sqlalchemy.orm import Session
from backend.database.session import get_db
from backend.schemas.auth import AuthenticatedUser
from backend.security.auth import get_current_user
from backend.security.rate_limiter import check_rate_limit


def get_current_user_with_rate_limit(
    current_user: AuthenticatedUser = Depends(get_current_user)
) -> AuthenticatedUser:
    """
    FastAPI dependency that resolves the authenticated user AND enforces
    a default rate limit (20 requests per minute per user).
    
    Raises 401 if unauthorized, or 429 if rate limit is exceeded.
    """
# Enforce sliding window limit: 20 requests / 60 seconds
    check_rate_limit(user_id=current_user.id, limit=20, window_seconds=60)
    return current_user


# Initialize and cache ChromaVectorStore singleton
from backend.repositories.base_vector_store import BaseVectorStore
from backend.repositories.chroma_vector_store import ChromaVectorStore

_vector_store_instance = ChromaVectorStore()


def get_vector_store() -> BaseVectorStore:
    """
    FastAPI dependency yielding the configured vector store database client interface.
    """
    return _vector_store_instance
