import pytest
from fastapi.testclient import TestClient
from backend.graph.builder import build_graph
from backend.graph.state import GraphState


@pytest.fixture
def auth_headers(generate_valid_jwt) -> dict:
    """Fixture providing valid Authorization headers for testing."""
    token = generate_valid_jwt(sub="usr-graph-test", email="graph@test.com")
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def test_graph_initialization():
    """
    Validates that build_graph compiles cleanly with SQLite checkpointers
    and returns a runnable graph engine instance.
    """
    # Compile graph in-memory to prevent disk generation
    runnable = build_graph(db_path=":memory:")
    assert runnable is not None
    # Verify we can extract graph configuration schema
    assert hasattr(runnable, "get_state")
    assert hasattr(runnable, "invoke")


def test_graph_invocation_direct():
    """
    Directly invokes the compiled LangGraph workflow using in-memory SQLite checkpoints
    to verify state transitions, node execution, and metadata updating.
    """
    graph = build_graph(db_path=":memory:")
    config = {"configurable": {"thread_id": "test-thread-uuid-1"}}
    
    initial_state = {
        "user_id": "usr-direct-1",
        "query": "What is the graduation policy?",
        "documents": [],
        "retrieved_chunks": [],
        "answer": "",
        "metadata": {}
    }

    # Execute workflow
    result = graph.invoke(initial_state, config=config)

    # Assert outputs from the validation and stub RAG nodes
    assert result["query"] == "What is the graduation policy?"
    assert result["user_id"] == "usr-direct-1"
    assert "mock answer" in result["answer"].lower()
    assert "graduation policy" in result["answer"]
    assert "processed_at" in result["metadata"]
    assert result["metadata"]["node"] == "self_rag"


def test_graph_checkpoint_persistence():
    """
    Verifies that LangGraph's checkpointer successfully persists and retrieves
    state across multiple execution sequences on the same thread ID.
    """
    graph = build_graph(db_path=":memory:")
    config = {"configurable": {"thread_id": "stateful-thread-100"}}

    initial_state = {
        "user_id": "usr-stateful-1",
        "query": "Checkpoint state retention test.",
        "documents": [],
        "retrieved_chunks": [],
        "answer": "",
        "metadata": {}
    }

    # Invoke graph first time
    graph.invoke(initial_state, config=config)

    # Retrieve state values saved in the SQLite checkpointer
    saved_state = graph.get_state(config)
    assert saved_state.values is not None
    assert saved_state.values["query"] == "Checkpoint state retention test."
    assert "mock answer" in saved_state.values["answer"].lower()


def test_api_chat_endpoint(client: TestClient, auth_headers: dict):
    """
    Tests the POST /chat route to confirm JWT validation, rate limiting,
    security scanning, and LangGraph execution integration.
    """
    payload = {
        "query": "Can you retrieve the enrollment details?",
        "thread_id": "api-thread-uuid-200"
    }
    
    response = client.post("/chat", json=payload, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["thread_id"] == "api-thread-uuid-200"
    assert "mock answer" in data["answer"].lower()
    assert "enrollment details" in data["answer"]
    assert "processed_at" in data["metadata"]
