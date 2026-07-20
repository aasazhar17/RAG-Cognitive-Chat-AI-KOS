import pytest
from fastapi.testclient import TestClient


def test_root_endpoint(client: TestClient):
    """
    Validates that the root API endpoint returns successfully with project details.
    """
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "project" in data
    assert data["project"] == "AI-KOS"
    assert "version" in data

    # Verify that middleware attached tracking headers
    assert "X-Correlation-ID" in response.headers
    assert "X-Process-Time" in response.headers


def test_health_check_endpoint(client: TestClient):
    """
    Validates that the health check endpoint performs database/cache checks.
    """
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "services" in data
    assert data["services"]["database"] == "healthy"
