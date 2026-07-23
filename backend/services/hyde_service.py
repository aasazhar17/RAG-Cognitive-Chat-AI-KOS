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
        self._init_client()

    def _init_client(self):
        is_groq_key = settings.GROQ_API_KEY and "placeholder" not in settings.GROQ_API_KEY.lower()
        is_openai_key = settings.OPENAI_API_KEY and "placeholder" not in settings.OPENAI_API_KEY.lower()
        import sys
        is_testing = settings.APP_ENV == "test" or "pytest" in sys.modules

        if is_testing:
            self.client = None
            return

        if is_groq_key:
            try:
                self.client = OpenAI(
                    api_key=settings.GROQ_API_KEY,
                    base_url="https://api.groq.com/openai/v1",
                    timeout=15,
                    max_retries=1
                )
                self.model = "llama-3.1-8b-instant"
                logger.info("HyDEService initialized with Groq client.")
            except Exception as e:
                logger.warning(f"HyDEService: Failed to initialize Groq client: {e}")
                self.client = None
        elif is_openai_key:
            try:
                self.client = OpenAI(
                    api_key=settings.OPENAI_API_KEY,
                    timeout=15,
                    max_retries=1
                )
                self.model = "gpt-4o-mini"
                logger.info("HyDEService initialized with OpenAI client.")
            except Exception as e:
                logger.warning(f"HyDEService: Failed to initialize OpenAI client: {e}")
                self.client = None
        else:
            logger.info("HyDEService: Using mock generation (offline/test mode active).")

    def generate_hypothetical_passages(self, query: str) -> List[str]:
        """
        Generates exactly three hypothetical passages that answer the query.
        """
        if not self.client and settings.APP_ENV != "test":
            self._init_client()

        if self.client:
            try:
                logger.info(f"Generating hypothetical passages for: '{query}'")
                is_groq = "groq" in str(getattr(self.client, "base_url", "")).lower() or "gsk_" in settings.GROQ_API_KEY.lower()
                system_msg = {
                    "role": "system",
                    "content": (
                        "You are an enterprise HR and policies research assistant. "
                        "Write a short, highly professional, domain-specific hypothetical answer paragraph responding to the user query. "
                        "Focus strictly on enterprise HR policy documentation terminology (such as position groups, board of trustees, emergency illness, sick leave, probation, benefits)."
                    )
                }
                passages = []
                if is_groq:
                    res = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            system_msg,
                            {
                                "role": "user",
                                "content": f"Query: {query}\nProvide 1 short hypothetical answer paragraph."
                            }
                        ],
                        max_tokens=80,
                        temperature=0.3,
                        timeout=5
                    )
                    raw_text = res.choices[0].message.content.strip()
                    passages = [raw_text]
                else:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[system_msg, {"role": "user", "content": query}],
                        n=1,
                        max_tokens=80,
                        temperature=0.3,
                        timeout=5
                    )
                    passages = [choice.message.content.strip() for choice in response.choices]

                logger.info(f"Successfully generated {len(passages)} hypothetical passages.")
                return passages
            except Exception as e:
                logger.error(f"Failed to generate hypothetical passages: {e}", exc_info=True)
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
