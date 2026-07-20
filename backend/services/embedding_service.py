import logging
from typing import List
from openai import OpenAI
from backend.config.config import settings
from backend.cache.embedding_cache import EmbeddingCache

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Service generating text embeddings using OpenAI's 'text-embedding-3-small' model.
    Falls back to deterministic mock vectors during offline unit testing or when key is placeholder.
    """
    def __init__(self):
        self.client = None
        self.model = "text-embedding-3-small"
        self.dimension = 1536  # Default dimension size for text-embedding-3-small
        self.cache = EmbeddingCache()

        is_placeholder_key = "placeholder" in settings.OPENAI_API_KEY.lower() or not settings.OPENAI_API_KEY
        import sys
        is_testing = settings.APP_ENV == "test" or "pytest" in sys.modules

        if not is_placeholder_key and not is_testing:
            try:
                self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
                logger.info(f"EmbeddingService initialized with model {self.model}.")
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI client. Mock fallback enabled. Error: {e}")
                self.client = None
        else:
            logger.info("Using mock embedding vectors (offline/test mode active).")

    def get_embedding(self, text: str) -> List[float]:
        """
        Generates embedding vector for a single text, pulling from the Upstash Redis cache if present.
        """
        # Try checking cache first
        cached_vector = self.cache.get(text)
        if cached_vector is not None:
            return cached_vector

        # Otherwise generate embedding on miss
        embedding = None
        if self.client:
            try:
                response = self.client.embeddings.create(
                    input=[text],
                    model=self.model
                )
                embedding = response.data[0].embedding
            except Exception as e:
                logger.error(f"Failed to generate OpenAI embedding: {e}", exc_info=True)
                raise ValueError(f"OpenAI embedding generation failed: {e}")
        else:
            # Deterministic offline mock vector generation (1536 dimensions)
            # Sum character codes to produce unique mock vector for testing assertions
            char_sum = sum(ord(c) for c in text)
            mock_val = (char_sum % 100) / 100.0
            embedding = [mock_val] * self.dimension

        # Cache miss: store in cache and return
        self.cache.set(text, embedding)
        return embedding

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embedding vectors for a list of texts in batch.
        """
        if self.client:
            try:
                response = self.client.embeddings.create(
                    input=texts,
                    model=self.model
                )
                return [item.embedding for item in response.data]
            except Exception as e:
                logger.error(f"Failed to generate batch OpenAI embeddings: {e}", exc_info=True)
                raise ValueError(f"OpenAI batch embedding generation failed: {e}")

        # Batch mock vector generation
        return [self.get_embedding(text) for text in texts]
