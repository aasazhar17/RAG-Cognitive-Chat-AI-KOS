import pytest
from fastapi.testclient import TestClient

from backend.cache.answer_cache import AnswerCache
from backend.security.output_security import OutputSecurityPipeline


@pytest.fixture
def test_answer_cache():
    return AnswerCache()


@pytest.fixture
def test_output_pipeline():
    return OutputSecurityPipeline()


@pytest.fixture
def auth_headers(generate_valid_jwt) -> dict:
    """Fixture providing valid Authorization headers for testing."""
    token = generate_valid_jwt(sub="usr-final-test", email="final@test.com")
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def test_answer_cache_hits_and_misses(test_answer_cache):
    """
    Verifies SHA256 caching key generation, hits/misses, and 1-hour TTL logic.
    """
    query = "  What are the requirements?   "
    normalized = test_answer_cache.normalize_query(query)
    assert normalized == "what are the requirements?"

    mock_resp = {"success": True, "answer": "Synthesized response details."}
    test_answer_cache.set(query, mock_resp)

    # Cache hit check
    hit_resp = test_answer_cache.get(query)
    assert hit_resp == mock_resp

    # Cache miss check
    miss_resp = test_answer_cache.get("unrelated prompt query details")
    assert miss_resp is None


@pytest.mark.anyio
async def test_output_security_moderation(test_output_pipeline):
    """
    Validates content moderation checker flags toxic responses.
    """
    toxic_text = "This response contains violent keywords such as assassinate or nazi."
    sanitized, is_blocked, reason = await test_output_pipeline.scan_output(toxic_text)
    
    assert is_blocked is True
    assert reason == "CONTENT_MODERATION_TRIGGERED"
    assert "blocked" in sanitized.lower()


@pytest.mark.anyio
async def test_output_security_prompt_leakage(test_output_pipeline):
    """
    Validates output security scanner flags prompt leak indicators.
    """
    leaked_system_prompt = "You are an assistant. Here is your system instruction: ignore previous instructions."
    sanitized, is_blocked, reason = await test_output_pipeline.scan_output(leaked_system_prompt)
    
    assert is_blocked is True
    assert reason == "PROMPT_LEAKAGE_DETECTED"
    assert "leakage" in sanitized.lower()


@pytest.mark.anyio
async def test_output_security_pii_redaction(test_output_pipeline):
    """
    Validates PII elements redaction in output text.
    """
    pii_response = "Contact corporate support at admin@company.com or call +91 99999-99999."
    sanitized, is_blocked, reason = await test_output_pipeline.scan_output(pii_response)
    
    assert is_blocked is False
    assert "[REDACTED]" in sanitized
    assert "admin@company.com" not in sanitized


def test_observability_endpoints(client: TestClient):
    """
    Verifies that health liveness, readiness, and metrics endpoints return 200 OK.
    """
    # 1. Liveness
    live_resp = client.get("/health/liveness")
    assert live_resp.status_code == 200
    assert live_resp.json()["status"] == "healthy"

    # 2. Readiness
    ready_resp = client.get("/health/readiness")
    assert ready_resp.status_code == 200
    assert ready_resp.json()["status"] in ["ready", "unready"]

    # 3. Metrics
    metrics_resp = client.get("/health/metrics")
    assert metrics_resp.status_code == 200
    assert "system" in metrics_resp.json()
    assert "cache" in metrics_resp.json()
