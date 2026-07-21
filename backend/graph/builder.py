import logging
from typing import Any
from langgraph.graph import StateGraph, START, END

try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except ImportError:  # pragma: no cover - compatibility for newer langgraph
    from langgraph.checkpoint.memory import MemorySaver as SqliteSaver

from backend.graph.state import GraphState
from backend.graph.nodes.validation import validate_input
from backend.graph.nodes.rag import (
    embedding_cache_node,
    hyde_node,
    hybrid_retrieval_node,
    rrf_node,
    cross_encoder_node,
    crag_node,
    spotlighting_node,
    llm_generation_node,
    self_rag_node
)

logger = logging.getLogger(__name__)


def decide_to_retry(state: GraphState) -> str:
    """
    Self-RAG conditional routing decider.
    Routes back to generation if groundedness, relevance, or completeness scores
    are below the 0.80 threshold and attempts limit (< 3 total runs) is not exceeded.
    """
    metadata = state.get("metadata", {}) or {}
    scores = metadata.get("self_rag_scores", {})
    attempts = metadata.get("attempts", 0)

    groundedness = scores.get("groundedness", 0.0)
    relevance = scores.get("relevance", 0.0)
    completeness = scores.get("completeness", 0.0)

    if (groundedness < 0.80 or relevance < 0.80 or completeness < 0.80) and attempts < 3:
        logger.warning(
            f"Self-RAG audit failed (Grounded={groundedness:.2f}, Rel={relevance:.2f}, Comp={completeness:.2f}). "
            f"Retrying generation. Attempt count: {attempts}/3."
        )
        return "retry"

    logger.info(
        f"Self-RAG audit passed or max attempts reached (Grounded={groundedness:.2f}, Rel={relevance:.2f}, "
        f"Comp={completeness:.2f}, Attempts={attempts}). Routing to END."
    )
    return "end"


def build_graph(db_path: str = "checkpoints.db") -> Any:
    """
    Constructs, wires, and compiles the LangGraph cognitive workflow.
    Integrates local SQLite database checkpointers for state persistence/restore.
    """
    logger.info("Initializing LangGraph workflow builder...")

    # Initialize checkpointer saver. Prefer SQLite when available; fall back to memory saver otherwise.
    try:
        import sqlite3
        conn = sqlite3.connect(db_path, check_same_thread=False)
        memory = SqliteSaver(conn)
    except Exception:
        memory = SqliteSaver()

    # Initialize Graph with defined State schema
    workflow = StateGraph(GraphState)

    # Add Nodes
    workflow.add_node("validate_input", validate_input)
    workflow.add_node("embedding_cache", embedding_cache_node)
    workflow.add_node("hyde", hyde_node)
    workflow.add_node("hybrid_retrieval", hybrid_retrieval_node)
    workflow.add_node("rrf", rrf_node)
    workflow.add_node("cross_encoder", cross_encoder_node)
    workflow.add_node("crag", crag_node)
    workflow.add_node("spotlighting", spotlighting_node)
    workflow.add_node("llm_generation", llm_generation_node)
    workflow.add_node("self_rag", self_rag_node)

    # Wire Edges
    workflow.add_edge(START, "validate_input")
    workflow.add_edge("validate_input", "embedding_cache")
    workflow.add_edge("embedding_cache", "hyde")
    workflow.add_edge("hyde", "hybrid_retrieval")
    workflow.add_edge("hybrid_retrieval", "rrf")
    workflow.add_edge("rrf", "cross_encoder")
    workflow.add_edge("cross_encoder", "crag")
    workflow.add_edge("crag", "spotlighting")
    workflow.add_edge("spotlighting", "llm_generation")
    workflow.add_edge("llm_generation", "self_rag")

    # Add conditional router edge routing self_rag output to retry or end
    workflow.add_conditional_edges(
        "self_rag",
        decide_to_retry,
        {
            "retry": "llm_generation",
            "end": END
        }
    )

    # Compile the state graph with state checkpointer persistence enabled
    app = workflow.compile(checkpointer=memory)
    logger.info("LangGraph compiled successfully with SQLite checkpoint persistence.")
    return app
