import logging
import socket
from contextlib import asynccontextmanager
from fastapi import FastAPI
import uvicorn

from backend.config.config import settings
from backend.config.logging_config import setup_logging
from backend.api.exceptions import register_exception_handlers
from backend.api.middleware import setup_middlewares
from backend.api.endpoints.core import router as core_router
from backend.api.endpoints.documents import router as documents_router
from backend.api.endpoints.observability import router as observability_router
from backend.database.session import engine
from backend.security.rate_limiter import rate_limiter
from backend.graph.nodes.rag import prewarm_runtime_services

logger = logging.getLogger("backend.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handles startup and shutdown event hooks for database pools and cache connections.
    """
    # 1. Initialize Logging Configuration
    setup_logging()
    logger.info(f"Initializing {settings.APP_NAME} FastAPI application...")
    logger.info(f"Configured Environment Target: {settings.APP_ENV}")

    # 2. Database Tables Scaffolding (Safe for SQLite dev workflows)
    if settings.DATABASE_URL.startswith("sqlite"):
        try:
            from backend.database.base import Base
            Base.metadata.create_all(bind=engine)
            logger.info("Local SQLite database initialized.")
        except Exception as e:
            logger.critical(f"Failed to bootstrap database metadata schemas. Error: {e}")

    # Prewarm runtime services (like RAG pipelines, vector DB connections)
    prewarm_runtime_services()

    yield

    # 3. Shutdown Event Hooks
    logger.info("Commencing application shutdown hooks...")

    # Close Redis client connection pool
    if rate_limiter.redis_client:
        try:
            rate_limiter.redis_client.close()
            logger.info("Redis cache client connection closed.")
        except Exception as e:
            logger.error(f"Error closing Redis client pool connection: {e}")

    # Dispose of SQL engine pool
    try:
        engine.dispose()
        logger.info("SQL database connections pool disposed.")
    except Exception as e:
        logger.error(f"Error disposing SQL database connections pool: {e}")

    logger.info("AI-KOS application shutdown complete.")


# Instantiate primary FastAPI Application
app = FastAPI(
    title=settings.APP_NAME,
    description="Enterprise AI Knowledge Operating System (AI-KOS) REST API Foundation",
    version="1.0.0",
    lifespan=lifespan
)

# Initialize Middlewares (CORS, timing, trace logging)
setup_middlewares(app)

# Register Exception Handlers
register_exception_handlers(app)

# Include API Routers
app.include_router(core_router)
app.include_router(documents_router)
app.include_router(observability_router)


def find_free_port(host: str, start_port: int, max_tries: int = 20) -> int:
    """Return the first available TCP port starting from start_port."""
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free port found in range {start_port}-{start_port + max_tries - 1}")


def run_server() -> None:
    """Launch the FastAPI app with a graceful fallback if the preferred port is busy."""
    setup_logging()
    host = settings.APP_HOST
    preferred_port = int(settings.APP_PORT)
    port = find_free_port(host, preferred_port)
    if port != preferred_port:
        logger.warning(
            "Port %s is busy; starting backend on fallback port %s instead.",
            preferred_port,
            port,
        )
    uvicorn.run(app, host=host, port=port, reload=False)


if __name__ == "__main__":
    run_server()
