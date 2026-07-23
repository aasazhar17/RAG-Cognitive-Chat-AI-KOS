import re
import json
import time
import logging
import hashlib
import copy
from typing import Dict, Any, Optional
import redis

from backend.config.config import settings

logger = logging.getLogger(__name__)


class AnswerCache:
    """
    RAG Answer Cache utilizing Upstash Redis (falling back to local in-memory dict
    if Redis is unavailable or during testing). Normalizes queries and keys them
    using SHA256 hashes. TTL is set to 1 hour.
    """
    def __init__(self):
        self.redis_client = None
        self.local_cache = {}
        self.ttl_seconds = 3600  # 1 Hour
        self.hits = 0
        self.misses = 0

        import sys
        is_testing = settings.APP_ENV == "test" or "pytest" in sys.modules
        if settings.REDIS_HOST and "placeholder" not in settings.REDIS_HOST.lower() and not is_testing:
            import socket
            is_reachable = False
            try:
                with socket.create_connection(
                    (settings.REDIS_HOST, int(settings.REDIS_PORT)),
                    timeout=0.5
                ):
                    is_reachable = True
            except Exception:
                is_reachable = False

            if is_reachable:
                try:
                    self.redis_client = redis.Redis(
                        host=settings.REDIS_HOST,
                        port=settings.REDIS_PORT,
                        password=settings.REDIS_PASSWORD,
                        ssl=settings.REDIS_SSL,
                        socket_timeout=2.0
                    )
                    self.redis_client.ping()
                    logger.info("AnswerCache connected to Upstash Redis.")
                except Exception as e:
                    logger.warning(f"AnswerCache: Redis connection failed, using local in-memory fallback. Error: {e}")
                    self.redis_client = None
            else:
                logger.info("Redis server not reachable, using local in-memory fallback immediately.")
                self.redis_client = None
        else:
            logger.info("AnswerCache initialized with local in-memory store.")

    def normalize_query(self, query: str) -> str:
        """
        Normalizes query string: lowercase, strip outer spacing, collapse internal duplicate spaces.
        """
        if not query:
            return ""
        return re.sub(r"\s+", " ", query.strip().lower())

    def _get_key(self, normalized_query: str) -> str:
        """
        Computes the SHA256 hash representing cache key of normalized query string.
        """
        sha = hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()
        return f"answer:{sha}"

    def get(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Checks cache for RAG answer response. Computes hit latency.
        """
        start_time = time.perf_counter()
        normalized = self.normalize_query(query)
        if not normalized:
            return None

        key = self._get_key(normalized)
        cached_val = None

        if self.redis_client:
            try:
                data = self.redis_client.get(key)
                if data:
                    cached_val = json.loads(data)
            except Exception as e:
                logger.error(f"Failed to read from Redis cache: {e}")
        else:
            cached_val = self.local_cache.get(key)

        latency = time.perf_counter() - start_time
        if cached_val is not None:
            self.hits += 1
            logger.info(f"CACHE HIT (Answer): resolved answer in {latency * 1000:.2f}ms for: '{query}'")
            return copy.deepcopy(cached_val)

        self.misses += 1
        logger.info(f"CACHE MISS (Answer): query answer not cached for: '{query}'")
        return None

    def set(self, query: str, response_data: Dict[str, Any]) -> None:
        """
        Saves query response into cache with 1 Hour TTL.
        """
        normalized = self.normalize_query(query)
        if not normalized or not response_data:
            return

        # Do not cache mock/fallback answers
        ans = str(response_data.get("answer", "") or response_data.get("output", ""))
        if "Based on the provided contexts, here is the relevant information:" in ans and "AI-KOS Technologies Pvt." in ans:
            logger.info("Skipping cache for fallback answer.")
            return

        key = self._get_key(normalized)
        serialized = json.dumps(response_data)

        if self.redis_client:
            try:
                self.redis_client.setex(key, self.ttl_seconds, serialized)
                logger.debug(f"Saved answer to Redis cache for key: {key}")
            except Exception as e:
                logger.error(f"Failed to write to Redis cache: {e}")
        else:
            self.local_cache[key] = copy.deepcopy(response_data)
            logger.debug(f"Saved answer to local in-memory cache for key: {key}")

    def get_stats(self) -> Dict[str, Any]:
        """Return hit/miss counters and computed hit ratio."""
        total = self.hits + self.misses
        hit_ratio = round((self.hits / total), 4) if total else 0.0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_ratio": hit_ratio,
            "total": total,
        }

    def clear(self) -> None:
        """Clears all cached answer data from Redis or local fallback."""
        if self.redis_client:
            try:
                keys = self.redis_client.keys("answer:*") or []
                if keys:
                    self.redis_client.delete(*keys)
                logger.info("Cleared answer cache in Redis.")
            except Exception as e:
                logger.error(f"Failed to clear Redis answer cache: {e}")
        else:
            self.local_cache.clear()
            logger.info("Cleared answer cache in local in-memory store.")
