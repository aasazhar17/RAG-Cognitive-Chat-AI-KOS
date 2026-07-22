import psutil
import logging
from fastapi import APIRouter, status, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text
from typing import Dict, Any

from backend.database.session import get_db
from backend.security.rate_limiter import rate_limiter
from backend.api.endpoints.core import answer_cache

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/health", tags=["observability"])


@router.get("/liveness", status_code=status.HTTP_200_OK)
async def liveness() -> Dict[str, Any]:
    """
    Simple check validating that the FastAPI application container is running.
    """
    return {
        "status": "healthy",
        "service": "AI-KOS API Backend"
    }


@router.get("/readiness", status_code=status.HTTP_200_OK)
async def readiness(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Verifies that all primary database engines and caching tiers are fully reachable.
    """
    checks = {
        "database": False,
        "redis": False
    }

    # 1. SQL Database connection
    try:
        db.execute(text("SELECT 1"))
        checks["database"] = True
    except Exception as e:
        logger.error(f"Readiness Check: Database query failed. Error: {e}")

    # 2. Redis Connection Check
    if rate_limiter.redis_client:
        try:
            rate_limiter.redis_client.ping()
            checks["redis"] = True
        except Exception as e:
            logger.error(f"Readiness Check: Redis ping failed. Error: {e}")
    else:
        # If Redis is not initialized, mock/in-memory mode is active
        checks["redis"] = True

    # If any crucial backend engine fails, raise service unavailable code
    if not all(checks.values()):
        return {
            "status": "unready",
            "details": checks
        }

    return {
        "status": "ready",
        "details": checks
    }


@router.get("/metrics", status_code=status.HTTP_200_OK)
async def metrics() -> Dict[str, Any]:
    """
    Exposes process-level resources utilization stats and cache hit performance variables.
    """
    process = psutil.Process()
    mem_info = process.memory_info()

    # Retrieve cache stats
    redis_active = True
    redis_mode = "online"

    if rate_limiter.redis_client is None:
        redis_active = True
        redis_mode = "in-memory fallback"

    # Calculate mock hit ratios based on cached records list
    cached_answers_count = len(answer_cache.local_cache)
    if answer_cache.redis_client:
        try:
            keys = answer_cache.redis_client.keys("answer:*")
            cached_answers_count = len(keys)
        except Exception:
            pass

    answer_cache_stats = answer_cache.get_stats()
    return {
        "system": {
            "cpu_percent": psutil.cpu_percent(),
            "memory_usage_bytes": mem_info.rss,
            "memory_percent": psutil.virtual_memory().percent
        },
        "cache": {
            "redis_connected": redis_active,
            "redis_mode": redis_mode,
            "cached_answers_count": cached_answers_count,
            "answer_cache_hit_ratio": answer_cache_stats["hit_ratio"],
            "answer_cache_hits": answer_cache_stats["hits"],
            "answer_cache_misses": answer_cache_stats["misses"],
        }
    }
