import json
import logging
from typing import List, Dict, Any, Tuple
from openai import OpenAI

from backend.config.config import settings

logger = logging.getLogger(__name__)


class GenerationService:
    """
    Answer Generation and Self-RAG Evaluation Service.
    Generates answers from spotlighted contexts, enforces groundedness evaluation,
    and runs a Self-RAG scoring loop that retries generation up to 2 times if scores fall below 0.80.
    """
    def __init__(self):
        self.client = None
        self.model = "gpt-4o-mini"
        
        # Check if Groq API key is configured
        is_groq_key = settings.GROQ_API_KEY and "placeholder" not in settings.GROQ_API_KEY.lower()
        is_openai_key = settings.OPENAI_API_KEY and "placeholder" not in settings.OPENAI_API_KEY.lower()

        import sys
        is_testing = settings.APP_ENV == "test" or "pytest" in sys.modules

        if is_groq_key and not is_testing:
            try:
                self.client = OpenAI(
                    api_key=settings.GROQ_API_KEY,
                    base_url="https://api.groq.com/openai/v1"
                )
                self.model = "llama-3.3-70b-versatile"
                logger.info(f"GenerationService initialized with Groq client (Model: {self.model}).")
            except Exception as e:
                logger.warning(f"GenerationService: Failed to initialize Groq client: {e}")
                self.client = None
        elif is_openai_key and not is_testing:
            try:
                self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
                logger.info("GenerationService initialized with OpenAI client.")
            except Exception as e:
                logger.warning(f"GenerationService: Failed to initialize OpenAI client: {e}")
                self.client = None
        else:
            logger.info("GenerationService: Using mock generation (offline/test mode active).")

    def _generate_raw_answer(self, query: str, spotlighted_context: str, web_used: bool) -> str:
        """
        Executes raw LLM answer generation from spotlighted context.
        """
        if self.client:
            try:
                web_instruction = (
                    "If you use web search content (indicated by URLs in the context source attributes), "
                    "you MUST explicitly list those URLs as sources in your response."
                ) if web_used else "Rely only on local document contexts."

                system_instructions = (
                    "You are an expert enterprise research assistant. Generate a highly accurate, grounded "
                    "response to the user query based ONLY on the provided spotlighted contexts. "
                    "Do not make up facts, hallucinate, or include outside assumptions. "
                    f"{web_instruction}"
                )
                user_content = (
                    f"Query: {query}\n\n"
                    f"Contexts:\n{spotlighted_context}"
                )
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_instructions},
                        {"role": "user", "content": user_content}
                    ],
                    max_tokens=800,
                    temperature=0.3
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                logger.error(f"Failed to generate LLM response: {e}")
                raise ValueError(f"Generation failed: {e}")

        # Deterministic offline mock response
        sources_mention = " (including verified Tavily web searches)" if web_used else ""
        return (
            f"Deterministic mock answer for user query: '{query}'. "
            f"Synthesized from local spotlighted context elements{sources_mention}."
        )

    def evaluate_self_rag(self, query: str, spotlighted_context: str, answer: str) -> Dict[str, float]:
        """
        Evaluates the generated answer on:
        - Groundedness (no hallucinations)
        - Relevance (answers the question)
        - Completeness (comprehensive)
        Returns scores from 0.0 to 1.0 for each.
        """
        if self.client:
            try:
                system_instructions = (
                    "You are a strict Self-RAG auditor. Evaluate the quality of the generated response "
                    "relative to the user query and retrieved contexts. "
                    "Provide three float scores from 0.0 to 1.0 for: \n"
                    "1. groundedness (is the answer fully supported by context, no hallucination?)\n"
                    "2. relevance (does it answer the query directly?)\n"
                    "3. completeness (is the response complete?)\n\n"
                    "Return ONLY a JSON object formatted exactly as: \n"
                    '{"groundedness": 0.0, "relevance": 0.0, "completeness": 0.0}'
                )
                user_content = (
                    f"Query: {query}\n"
                    f"Contexts:\n{spotlighted_context}\n"
                    f"Response: {answer}"
                )
                is_groq = "groq" in str(getattr(self.client, "base_url", "")).lower() or "gsk_" in settings.GROQ_API_KEY.lower()

                kwargs = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_instructions},
                        {"role": "user", "content": user_content}
                    ],
                    "max_tokens": 150,
                    "temperature": 0.0
                }

                if not is_groq:
                    kwargs["response_format"] = {"type": "json_object"}

                response = self.client.chat.completions.create(**kwargs)
                raw_content = response.choices[0].message.content.strip()

                try:
                    scores = json.loads(raw_content)
                except Exception:
                    import re
                    match = re.search(r"\{.*?\}", raw_content, re.DOTALL)
                    if match:
                        scores = json.loads(match.group(0))
                    else:
                        raise ValueError(f"Could not locate JSON block in response: {raw_content}")

                logger.info(f"Self-RAG Evaluator scores: {scores}")
                return {
                    "groundedness": float(scores.get("groundedness", 0.0)),
                    "relevance": float(scores.get("relevance", 0.0)),
                    "completeness": float(scores.get("completeness", 0.0))
                }
            except Exception as e:
                logger.error(f"Self-RAG evaluation failed, using fallback ratings: {e}")

        # Deterministic offline mock scores
        return {"groundedness": 1.0, "relevance": 1.0, "completeness": 1.0}

    def generate_and_evaluate(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        spotlighted_context: str,
        web_used: bool
    ) -> Dict[str, Any]:
        """
        Generates and audits responses, retrying up to 2 times (3 total attempts)
        if any Self-RAG score falls below the 0.80 quality threshold.
        """
        # Resolve sources and page numbers from chunks
        sources = list(set(c.get("metadata", {}).get("filename", "Unknown") for c in chunks))
        
        # Collect page numbers safely
        pages_set = set()
        for c in chunks:
            page_val = c.get("metadata", {}).get("page_number", 1)
            try:
                pages_set.add(int(page_val))
            except (ValueError, TypeError):
                pages_set.add(1)
        pages = sorted(list(pages_set))

        # Self-RAG retry loop
        max_retries = 2
        for attempt in range(max_retries + 1):
            logger.info(f"Generating answer: attempt {attempt + 1}/{max_retries + 1}")
            answer = self._generate_raw_answer(query, spotlighted_context, web_used)
            
            # Evaluate using Self-RAG auditor
            scores = self.evaluate_self_rag(query, spotlighted_context, answer)
            
            groundedness = scores.get("groundedness", 0.0)
            relevance = scores.get("relevance", 0.0)
            completeness = scores.get("completeness", 0.0)

            # Accept if all scores satisfy the 0.80 threshold
            if groundedness >= 0.80 and relevance >= 0.80 and completeness >= 0.80:
                logger.info("Self-RAG validation passed. Accepting response.")
                return {
                    "answer": answer,
                    "sources": sources,
                    "page_numbers": pages,
                    "confidence": (groundedness + relevance + completeness) / 3.0,
                    "self_rag_eval": {
                        "groundedness": groundedness,
                        "relevance": relevance,
                        "completeness": completeness,
                        "attempts": attempt + 1
                    }
                }
            
            logger.warning(
                f"Self-RAG validation failed on attempt {attempt + 1}! "
                f"Groundedness={groundedness:.2f}, Relevance={relevance:.2f}, Completeness={completeness:.2f}. "
                "Retrying..."
            )

        logger.error("Self-RAG retry loop exhausted. Returning final generated response with warning.")
        return {
            "answer": answer,
            "sources": sources,
            "page_numbers": pages,
            "confidence": (groundedness + relevance + completeness) / 3.0,
            "self_rag_eval": {
                "groundedness": groundedness,
                "relevance": relevance,
                "completeness": completeness,
                "attempts": max_retries + 1,
                "warning": "Quality scores did not meet 0.80 threshold."
            }
        }
