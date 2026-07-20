import pytest
from fastapi.testclient import TestClient


def test_rate_limiting_sliding_window(client: TestClient, generate_valid_jwt):
    """
    Validates that a single user can perform 20 successful requests within the sliding window,
    but the 21st request fails with a 429 Too Many Requests status and Retry-After header.
    """
    # Create valid JWT token for a specific user
    token = generate_valid_jwt(sub="usr-ratelimit-1", email="limiter@test.com")
    headers = {"Authorization": f"Bearer {token}"}

    # Execute 20 requests (which is the default limit per minute)
    for i in range(20):
        response = client.get("/protected", headers=headers)
        assert response.status_code == 200, f"Request {i+1} failed unexpectedly"

    # The 21st request must trigger 429 rate limits
    response_blocked = client.get("/protected", headers=headers)
    assert response_blocked.status_code == 429
    data = response_blocked.json()
    assert "Rate limit exceeded" in data["error"]["message"]
    
    # Confirm Retry-After header is injected and is a positive integer
    assert "Retry-After" in response_blocked.headers
    retry_after = int(response_blocked.headers["Retry-After"])
    assert retry_after >= 0
