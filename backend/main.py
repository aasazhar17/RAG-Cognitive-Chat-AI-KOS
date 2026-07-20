import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI

from backend.config.config import settings
from backend.config.logging_config import setup_logging
from backend.api.exceptions import register_exception_handlers
from backend.api.middleware import setup_middlewares
from backend.api.endpoints.core import router as core_router
from backend.api.endpoints.documents import router as documents_router
from backend.api.endpoints.observability import router as observability_router
from backend.database.session import engine
from backend.security.rate_limiter import rate_limiter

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
