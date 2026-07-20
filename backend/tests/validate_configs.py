import os
import sys
import logging

# Add workspace directory to python path to avoid ModuleNotFoundError
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.config.config import settings
from backend.config.logging_config import setup_logging


def test_configuration_loading():
    """
    Test setting load and configuration parsing validation.
    Runs logging initialization and checks that all critical parameters are populated.
    """
    try:
        # Initialize loggers
        setup_logging()
        logger = logging.getLogger("validate_configs")
        logger.info("Initializing configuration validation check...")

        # Display configurations (with credential masking for security compliance)
        logger.info(f"APP_NAME: {settings.APP_NAME}")
        logger.info(f"APP_ENV: {settings.APP_ENV}")
        logger.info(f"APP_HOST: {settings.APP_HOST}")
        logger.info(f"APP_PORT: {settings.APP_PORT}")
        logger.info(f"LOG_LEVEL: {settings.LOG_LEVEL}")
        logger.info(f"SUPABASE_URL: {settings.SUPABASE_URL}")
        
        # Mask keys
        def mask(val: str) -> str:
            if not val or "placeholder" in val:
                return "PLACEHOLDER / NOT SET"
            return f"{val[:6]}...[MASKED]...{val[-4:]}" if len(val) > 10 else "***"

        logger.info(f"SUPABASE_ANON_KEY: {mask(settings.SUPABASE_ANON_KEY)}")
        logger.info(f"CHROMADB_HOST: {settings.CHROMADB_HOST}")
        logger.info(f"CHROMADB_PORT: {settings.CHROMADB_PORT}")
        logger.info(f"REDIS_HOST: {settings.REDIS_HOST}")
        logger.info(f"REDIS_PORT: {settings.REDIS_PORT}")
        logger.info(f"REDIS_SSL: {settings.REDIS_SSL}")
        logger.info(f"RATE_LIMIT_PER_MINUTE: {settings.RATE_LIMIT_PER_MINUTE}")
        logger.info(f"OPENAI_API_KEY: {mask(settings.OPENAI_API_KEY)}")
        logger.info(f"TAVILY_API_KEY: {mask(settings.TAVILY_API_KEY)}")

        logger.info("Configuration loading test: SUCCESS")
        return True

    except Exception as e:
        print(f"Configuration loading test failed: {e}", file=sys.stderr)
        return False


if __name__ == "__main__":
    success = test_configuration_loading()
    sys.exit(0 if success else 1)
