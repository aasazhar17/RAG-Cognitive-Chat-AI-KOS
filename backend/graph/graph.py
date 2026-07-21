import logging
from backend.config.config import settings
from backend.graph.builder import build_graph

logger = logging.getLogger(__name__)

import sys
db_path = ":memory:" if (settings.APP_ENV == "test" or "pytest" in sys.modules) else "checkpoints.db"

# Build singleton compiled graph
graph_instance = build_graph(db_path=db_path)


def get_graph():
    """
    FastAPI dependency provider yielding the compiled LangGraph execution engine.
    Allows easy overrides during test suite configurations.
    """
    return graph_instance
