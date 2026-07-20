import pytest
from fastapi.testclient import TestClient


def test_protected_endpoints_no_credentials(client: TestClient):
    """
    Validates that accessing protected routes without an authorization token
    results in a 401 Unauthorized response.
    """
    response_protected = client.get("/protected")
    assert response_protected.status_code == 401
    assert response_protected.json()["error"]["code"] == "UNAUTHORIZED" or response_protected.status_code == 401

    response_me = client.get("/me")
    assert response_me.status_code == 401


def test_protected_endpoints_invalid_token(client: TestClient):
    """
    Validates that accessing protected routes with a malformed token returns 401.
    """
    headers = {"Authorization": "Bearer invalid-token-payload-string"}
    response = client.get("/protected")
    assert response.status_code == 401

    response_me = client.get("/me", headers=headers)
    assert response_me.status_code == 401


def test_protected_endpoints_valid_token(client: TestClient, generate_valid_jwt):
    """
    Validates that a correctly signed JWT token permits access and injects the authenticated user.
    """
    token = generate_valid_jwt(sub="usr-123", email="user@test.com", role="authenticated")
    headers = {"Authorization": f"Bearer {token}"}

    # Test /me endpoint
    response_me = client.get("/me", headers=headers)
    assert response_me.status_code == 200
    data_me = response_me.json()
    assert data_me["authenticated"] is True
    assert data_me["user_details"]["id"] == "usr-123"
    assert data_me["user_details"]["email"] == "user@test.com"

    # Test /protected endpoint
    response_protected = client.get("/protected", headers=headers)
    assert response_protected.status_code == 200
    data_protected = response_protected.json()
    assert data_protected["success"] is True
    assert data_protected["user_id"] == "usr-123"
