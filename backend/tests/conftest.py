import os
import sys
import pytest
import jwt
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from typing import Generator

# Add workspace directory to python path for testing discovery
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.main import app
from backend.config.config import settings
from backend.database.base import Base
from backend.database.session import get_db

# Configure isolated in-memory SQLite database engine for testing
TEST_DATABASE_URL = "sqlite:///:memory:"
test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False}
)
TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=test_engine
)


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    """
    Creates database schema structures inside the test in-memory database.
    """
    Base.metadata.create_all(bind=test_engine)
    yield
    Base.metadata.drop_all(bind=test_engine)


@pytest.fixture
def db_session() -> Generator[TestingSessionLocal, None, None]:
    """
    Yields an isolated, transaction-backed test database session.
    Rolls back any session additions after each test completes.
    """
    connection = test_engine.connect()
    transaction = connection.begin()
    session = TestingSessionLocal(bind=connection)

    yield session

    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def client(db_session) -> Generator[TestClient, None, None]:
    """
    Returns a FastAPI TestClient with standard database dependency overrides.
    """
    def _override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def generate_valid_jwt() -> Generator:
    """
    Fixture returning a helper function to create valid test JWT tokens.
    Signs symmetrically with HS256 using the configured secret key.
    """
    def _generate(sub: str = "test-user-id", email: str = "test@example.com", role: str = "authenticated"):
        payload = {
            "sub": sub,
            "email": email,
            "role": role,
            "user_metadata": {"name": "Test User"}
        }
        token = jwt.encode(
            payload,
            settings.SUPABASE_JWT_SECRET,
            algorithm="HS256"
        )
        return token
    return _generate
