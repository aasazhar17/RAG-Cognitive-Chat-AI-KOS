import logging
from typing import Dict, Any
from backend.graph.state import GraphState

logger = logging.getLogger(__name__)


def validate_input(state: GraphState) -> Dict[str, Any]:
    """
    LangGraph node verifying user query boundaries and formatting.
    Detects friendly greetings and performs fast query rewriting.
    """
    query = state.get("query", "").strip()
    logger.info(f"Graph Node [validation]: validating query: '{query}'")

    if not query:
        logger.warning("Graph validation failed: Empty query string.")
        return {"answer": "Error: Empty query string. Request aborted."}

    # Direct conversational greeting response
    greetings = {"hi", "hello", "hey", "namaste", "good morning", "good afternoon", "good evening", "hi there", "hello there", "who are you"}
    clean_q = query.lower().strip("!.,? ")
    if clean_q in greetings or clean_q.startswith(("hi ", "hello ", "hey ")):
        if len(clean_q.split()) <= 3:
            logger.info("Greeting detected. Returning instant conversational response.")
            return {
                "query": query,
                "answer": "Hello! I am your Enterprise AI-KOS Assistant. How can I help you today with Bristol Community College policies, the Employee Handbook, or general inquiries?"
            }

    search_query = query
    try:
        from openai import OpenAI
        from backend.config.config import settings
        if settings.GROQ_API_KEY and "placeholder" not in settings.GROQ_API_KEY.lower():
            client = OpenAI(
                api_key=settings.GROQ_API_KEY,
                base_url="https://api.groq.com/openai/v1",
                timeout=3,
                max_retries=1
            )
            res = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a search query translator and keyword refiner. "
                            "If the user query is in Hinglish, Hindi, or informal English with typos, "
                            "translate and convert it into a clear, standard English search query for an Employee Handbook document. "
                            "Output ONLY the translated English search query string without any quotes, explanation, or preamble."
                        )
                    },
                    {"role": "user", "content": query}
                ],
                max_tokens=50,
                temperature=0.0
            )
            translated = res.choices[0].message.content.strip()
            if translated and len(translated) > 2:
                search_query = translated
                logger.info(f"Query Rewriter: '{query}' -> '{search_query}'")
    except Exception as e:
        logger.warning(f"Query Rewriter fallback to original query: {e}")

    return {"query": query, "search_query": search_query}
