import logging
from typing import List
from openai import OpenAI
from backend.config.config import settings
from backend.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class HyDEService:
    """
    Hypothetical Document Embeddings (HyDE) service.
    Generates exactly three hypothetical answers to a user query using GPT,
    creates their cached embeddings, and merges them into a single query vector.
    """
    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service
        self.client = None
        self.model = "gpt-4o-mini"

        import sys
        is_testing = settings.APP_ENV == "test" or "pytest" in sys.modules
        is_placeholder_key = "placeholder" in settings.OPENAI_API_KEY.lower() or not settings.OPENAI_API_KEY

        if not is_placeholder_key and not is_testing:
            try:
                self.client = OpenAI(
                    api_key=settings.OPENAI_API_KEY,
                    timeout=15,
                    max_retries=1
                )
                logger.info("HyDEService initialized with OpenAI client.")
            except Exception as e:
                logger.warning(f"HyDEService: Failed to initialize OpenAI client. Fallback enabled. Error: {e}")
                self.client = None
        else:
            logger.info("HyDEService: Using mock generation (offline/test mode active).")

    def generate_hypothetical_passages(self, query: str) -> List[str]:
        """
        Generates exactly three hypothetical passages that answer the query.
        """
        if self.client:
            try:
                logger.info(f"Generating 3 hypothetical passages via OpenAI for: '{query}'")
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a helpful expert system. Write a short, hypothetical, highly professional "
                                "scientific or technical answer paragraph responding to the user's search query. "
                                "Focus on factual keywords that would appear in standard documentation."
                            )
                        },
                        {"role": "user", "content": query}
                    ],
                    n=3,
                    max_tokens=250,
                    temperature=0.7
                )
                passages = [choice.message.content for choice in response.choices]
                logger.info("Successfully generated 3 hypothetical passages.")
                return passages
            except Exception as e:
                logger.error(f"Failed to generate hypothetical passages: {e}", exc_info=True)
                # Fall back gracefully to mock passages if API call fails
                pass

        # Determinstic offline fallback
        logger.info(f"Returning deterministic mock passages for: '{query}'")
        return [
            f"Hypothetical answer variant alpha regarding: {query}. Factual search parameters align.",
            f"Hypothetical answer variant beta regarding: {query}. Detailed metadata outlines matching document criteria.",
            f"Hypothetical answer variant gamma regarding: {query}. System configurations and RAG parameters verification details."
        ]

    def get_hyde_embedding(self, query: str) -> List[float]:
        """
        Generates query embedding based on the average/merged vectors of the 3 hypothetical passages.
        """
        passages = self.generate_hypothetical_passages(query)
        
        # Get embeddings for each passage
        passage_embeddings = [self.embedding_service.get_embedding(p) for p in passages]

        if not passage_embeddings:
            # Fall back to original query embedding if error occurs
            return self.embedding_service.get_embedding(query)

        # Average the embeddings element-wise
        dim = len(passage_embeddings[0])
        merged_vector = [0.0] * dim

        for emb in passage_embeddings:
            for i in range(dim):
                merged_vector[i] += emb[i]

        num_passages = len(passage_embeddings)
        merged_vector = [val / num_passages for val in merged_vector]

        logger.info(f"Successfully generated and averaged HyDE embedding for query: '{query}'")
        return merged_vector
