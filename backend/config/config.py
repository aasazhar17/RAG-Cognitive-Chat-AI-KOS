from functools import lru_cache
from backend.config.settings import Settings


@lru_cache()
def get_settings() -> Settings:
    """
    Load settings as a singleton instance utilizing Least Recently Used cache
    to prevent multiple filesystem reads for environment loading.
    """
    return Settings()


# Instantiate global settings singleton
settings = get_settings()
