import logging
import time
from typing import Tuple, Optional
import redis
from fastapi import HTTPException, status
from backend.config.config import settings

logger = logging.getLogger(__name__)


class SlidingWindowRateLimiter:
    """
    Sliding window rate limiter using Upstash Redis / Standard Redis ZSET (Sorted Sets).
    Falls back to an in-memory dictionary during offline local development/tests.
    """
    def __init__(self):
        self.redis_client = None
        self.in_memory_cache = {}  # Fallback dictionary for testing/offline bootstrap

        import sys
        is_testing = settings.APP_ENV == "test" or "pytest" in sys.modules
        # Initialize real redis connection if host is configured and not a placeholder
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
                    # Upstash Redis URLs usually require SSL setup
                    self.redis_client = redis.Redis(
                        host=settings.REDIS_HOST,
                        port=settings.REDIS_PORT,
                        password=settings.REDIS_PASSWORD,
                        ssl=settings.REDIS_SSL,
                        socket_connect_timeout=2.0,
                        decode_responses=True
                    )
                    # Verify connection health
                    self.redis_client.ping()
                    logger.info(f"Rate Limiter connected to Redis at {settings.REDIS_HOST}:{settings.REDIS_PORT}")
                except Exception as e:
                    logger.warning(
                        f"Failed to connect to Redis. Defaulting to in-memory rate limiter. Error: {e}"
                    )
                    self.redis_client = None
            else:
                logger.info("Redis server not reachable, using in-memory rate limiter fallback immediately.")
                self.redis_client = None
        else:
            logger.info("Using in-memory rate limiter fallback.")

    def is_rate_limited(self, user_id: str, limit: int = 20, window_seconds: int = 60) -> Tuple[bool, int]:
        """
        Validates rate limiting for a specific user ID.
        Returns a tuple: (is_limited: bool, retry_after: int)
        """
        current_time = time.time()
        key = f"rate_limit:{user_id}"

        # --- Redis Sliding Window Algorithm ---
        if self.redis_client:
            try:
                pipe = self.redis_client.pipeline()
                # Remove request timestamps older than sliding window boundary
                pipe.zremrangebyscore(key, 0, current_time - window_seconds)
                # Fetch all remaining elements in window
                pipe.zrange(key, 0, -1, withscores=True)
                _, elements = pipe.execute()

                request_count = len(elements)

                if request_count < limit:
                    # Request is permitted, insert current timestamp
                    # Using timestamp as value and score
                    self.redis_client.zadd(key, {str(current_time): current_time})
                    self.redis_client.expire(key, window_seconds)
                    return False, 0
                else:
                    # Limit exceeded. Calculate time left for oldest request to drop out.
                    # elements is a list of (member, score) tuples. Oldest is first.
                    oldest_timestamp = float(elements[0][1])
                    retry_after = int(oldest_timestamp + window_seconds - current_time)
                    # Safety check
                    retry_after = max(1, retry_after)
                    return True, retry_after

            except Exception as e:
                logger.error(f"Redis rate limiting failed, falling back open. Error: {e}")
                # Fail-open strategy to prevent database downtime from blocking user actions
                return False, 0

        # --- In-Memory Sliding Window Fallback (Offline Testing) ---
        else:
            if key not in self.in_memory_cache:
                self.in_memory_cache[key] = []

            # Filter old requests
            self.in_memory_cache[key] = [
                t for t in self.in_memory_cache[key] if t > current_time - window_seconds
            ]

            if len(self.in_memory_cache[key]) < limit:
                self.in_memory_cache[key].append(current_time)
                return False, 0
            else:
                oldest_timestamp = self.in_memory_cache[key][0]
                retry_after = int(oldest_timestamp + window_seconds - current_time)
                retry_after = max(1, retry_after)
                return True, retry_after


# Instantiate global rate limiter singleton
rate_limiter = SlidingWindowRateLimiter()


def check_rate_limit(user_id: str, limit: int = 20, window_seconds: int = 60) -> None:
    """
    Validates rate limit for user. Raises HTTPException 429 if limit is exceeded.
    """
    is_limited, retry_after = rate_limiter.is_rate_limited(user_id, limit, window_seconds)
    if is_limited:
        logger.warning(f"Rate limit exceeded for user: {user_id}. Retry-After: {retry_after}s")
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please try again later.",
            headers={"Retry-After": str(retry_after)}
        )
