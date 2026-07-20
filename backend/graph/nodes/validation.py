import logging
from typing import Dict, Any
from backend.graph.state import GraphState

logger = logging.getLogger(__name__)


def validate_input(state: GraphState) -> Dict[str, Any]:
    """
    LangGraph node verifying user query boundaries and formatting.
    Ensures state query meets execution standard.
    """
    query = state.get("query", "").strip()
    logger.info(f"Graph Node [validation]: validating query: '{query}'")

    if not query:
        logger.warning("Graph validation failed: Empty query string.")
        return {"answer": "Error: Empty query query string. Request aborted."}

    # Mark validation complete, proceed to subsequent nodes
    return {"query": query}
