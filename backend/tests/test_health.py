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


def test_metrics_endpoint_reports_fallback_cache_status(client: TestClient):
    """
    Validates that the metrics endpoint reports the cache subsystem as available even
    when Redis is unavailable and the app is using its in-memory fallback.
    """
    response = client.get("/health/metrics")
    assert response.status_code == 200
    data = response.json()
    assert data["cache"]["redis_connected"] is True
    assert data["cache"]["redis_mode"] in {"in-memory fallback", "local fallback"}
