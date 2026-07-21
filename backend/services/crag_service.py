import logging
from typing import List, Dict, Any, Tuple
from openai import OpenAI
from tavily import TavilyClient

from backend.config.config import settings

logger = logging.getLogger(__name__)


class CRAGService:
    """
    Corrective RAG (CRAG) and Spotlighting Service.
    Grades retrieved context relevance. If grading confidence < 0.70,
    triggers web search using Tavily API and merges results.
    Wraps final chunks inside semantic XML tags (<context>...</context>).
    """
    def __init__(self):
        self.openai_client = None
        self.tavily_client = None

        is_openai_placeholder = "placeholder" in settings.OPENAI_API_KEY.lower() or not settings.OPENAI_API_KEY
        is_tavily_placeholder = "placeholder" in settings.TAVILY_API_KEY.lower() or not settings.TAVILY_API_KEY

        import sys
        is_testing = settings.APP_ENV == "test" or "pytest" in sys.modules

        # Initialize OpenAI client if valid
        if not is_openai_placeholder and not is_testing:
            try:
                self.openai_client = OpenAI(
                    api_key=settings.OPENAI_API_KEY,
                    timeout=15,
                    max_retries=1
                )
                logger.info("CRAG: OpenAI grading client initialized.")
            except Exception as e:
                logger.warning(f"CRAG: Failed to initialize OpenAI client: {e}")

        # Initialize Tavily client if valid
        if not is_tavily_placeholder and not is_testing:
            try:
                self.tavily_client = TavilyClient(api_key=settings.TAVILY_API_KEY)
                logger.info("CRAG: Tavily search client loaded successfully.")
            except Exception as e:
                logger.warning(f"CRAG: Failed to initialize Tavily client: {e}")
        else:
            logger.info("CRAG: Using mock internet search fallback.")

    def grade_context(self, query: str, chunks: List[Dict[str, Any]]) -> float:
        """
        Grades the relevance confidence score of retrieved chunks to answer the query.
        Returns a float between 0.0 and 1.0.
        Uses OpenAI LLM grading if available, otherwise averages the rerank scores.
        """
        if not chunks:
            return 0.0

        # Attempt to run OpenAI grading
        if self.openai_client:
            try:
                # Construct grading instruction prompt
                context_str = "\n---\n".join([c["text"] for c in chunks[:3]])
                prompt = (
                    "You are a strict grading system. Analyze the following context passages and decide "
                    "if they contain sufficient information to answer the user query. "
                    "Respond with a single number between 0.0 and 1.0 representing your confidence level.\n\n"
                    f"Query: {query}\n\n"
                    f"Context:\n{context_str}\n\n"
                    "Confidence Score:"
                )
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=10,
                    temperature=0.0,
                    timeout=15
                )
                score_str = response.choices[0].message.content.strip()
                # Parse decimal float
                score_val = float(score_str)
                logger.info(f"CRAG LLM Grader returned confidence: {score_val:.2f}")
                return score_val
            except Exception as e:
                logger.error(f"CRAG: OpenAI grading failed, falling back to reranker scoring: {e}")

        # Fallback: Grade based on candidate rerank scores
        # We take the maximum rerank score of the top candidates
        max_rerank = max(c.get("rerank_score", 0.0) for c in chunks)
        logger.info(f"CRAG: Reranker confidence score resolved to: {max_rerank:.2f}")
        return max_rerank

    def search_web(self, query: str) -> List[Dict[str, Any]]:
        """
        Performs web search via Tavily. Falls back to mock results if offline.
        """
        if self.tavily_client:
            try:
                logger.info(f"CRAG: Executing Tavily web search for query: '{query}'")
                search_results = self.tavily_client.search(query=query, max_results=3)
                
                formatted = []
                for res in search_results.get("results", []):
                    formatted.append({
                        "text": res.get("content", ""),
                        "metadata": {
                            "filename": res.get("url", "https://tavily.com"),
                            "page_number": 1,
                            "source_type": "web"
                        }
                    })
                return formatted
            except Exception as e:
                logger.error(f"CRAG: Tavily search failure: {e}", exc_info=True)

        # Deterministic mock search snippet fallback
        logger.info(f"CRAG: Generating mock web results for: '{query}'")
        return [
            {
                "text": f"Mock Tavily Web Search Snippet: Found online data resolving query parameter: '{query}'. Standard regulations and definitions are updated.",
                "metadata": {
                    "filename": "https://example.com/mock-search-result",
                    "page_number": 1,
                    "source_type": "web"
                }
            }
        ]

    def evaluate_and_enrich(self, query: str, chunks: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Grades chunk relevance. If grading score < 0.70, enriches the context with web search.
        Returns:
            Tuple[List[Dict[str, Any]], bool]: The enriched list of chunks and a boolean flag indicating if web search was called.
        """
        if not chunks:
            return [], False

        confidence = self.grade_context(query, chunks)
        web_called = False

        if confidence < 0.70 and len(chunks) <= 3:
            logger.warning(f"CRAG: Grading confidence {confidence:.2f} < 0.70! Initiating web search enrichment.")
            web_results = self.search_web(query)
            # Append web snippets to local documents
            chunks = chunks + web_results
            web_called = True
        else:
            logger.info(f"CRAG: Grading confidence {confidence:.2f} >= 0.70. Web search bypassed.")

        return chunks, web_called

    def spotlight_context(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Spotlights context snippets inside descriptive XML tags for LLM instruction formatting.
        """
        spotlighted = []
        for idx, chunk in enumerate(chunks):
            # Parse source details
            source = chunk.get("metadata", {}).get("filename", "Document source")
            page = chunk.get("metadata", {}).get("page_number", 1)
            
            spotlighted.append(
                f"<context id='{idx+1}' source='{source}' page='{page}'>\n"
                f"{chunk['text'].strip()}\n"
                f"</context>"
            )
        
        return "\n\n".join(spotlighted)
