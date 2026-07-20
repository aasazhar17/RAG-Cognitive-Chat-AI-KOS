from typing import TypedDict, List, Dict, Any


class GraphState(TypedDict):
    """
    State definition passed between LangGraph nodes during agentic execution workflows.
    """
    user_id: str
    query: str
    query_embedding: List[float]
    hyde_embedding: List[float]
    documents: List[Dict[str, Any]]
    retrieved_chunks: List[Dict[str, Any]]
    web_used: bool
    spotlighted_context: str
    answer: str
    metadata: Dict[str, Any]
