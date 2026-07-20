import logging.config
import sys
from typing import Dict, Any
from backend.config.config import settings


def get_logging_config() -> Dict[str, Any]:
    """
    Generate logging configuration dictionary based on application environment.
    Supports structured formats suitable for cloud log aggregators in production
    and human-readable console outputs in development.
    """
    log_level = settings.LOG_LEVEL

    # Production uses simple format, easily parsable by log routers (fluentd/vector)
    # or standard JSON formatters.
    format_str = (
        "[%(asctime)s] %(levelname)s in %(name)s (%(filename)s:%(lineno)d): %(message)s"
    )

    if settings.APP_ENV == "development":
        # Interactive development format (can be colored by terminals using standard codes)
        format_str = (
            "\033[90m%(asctime)s\033[0m | "
            "\033[1m%(levelname)-8s\033[0m | "
            "\033[36m%(name)s\033[0m:\033[36m%(filename)s:%(lineno)d\033[0m - "
            "%(message)s"
        )

    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "default": {
                "format": format_str,
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": sys.stdout,
                "formatter": "default",
            },
        },
        "root": {
            "level": log_level,
            "handlers": ["console"],
        },
        "loggers": {
            "uvicorn": {
                "level": "INFO",
                "handlers": ["console"],
                "propagate": False,
            },
            "uvicorn.error": {
                "level": "INFO",
                "handlers": ["console"],
                "propagate": False,
            },
            "uvicorn.access": {
                "level": "INFO",
                "handlers": ["console"],
                "propagate": False,
            },
        },
    }


def setup_logging() -> None:
    """
    Initialize the application global logging settings.
    Should be invoked during application startup in backend/api/main.py.
    """
    logging.config.dictConfig(get_logging_config())
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized in environment: {settings.APP_ENV} (Level: {settings.LOG_LEVEL})")
stream_handler = logging.StreamHandler(sys.stdout)
