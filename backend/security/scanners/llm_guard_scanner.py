import logging
from typing import Tuple, Dict, Any
from fastapi import HTTPException, status
from backend.config.config import settings

logger = logging.getLogger(__name__)

# Check if llm-guard is installed in environment
try:
    from llm_guard.input_scanners import PromptInjection, Toxicity, InvisibleText
    HAS_LLM_GUARD = True
except ImportError:
    HAS_LLM_GUARD = False


class LLMGuardScanner:
    """
    Wrapper for Layer 4: llm-guard scanners.
    Integrates Prompt Injection, Toxicity, and Invisible Character scanners.
    Falls back to robust heuristic rule matching if library or models are offline.
    """
    def __init__(self):
        self.prompt_injection_scanner = None
        self.toxicity_scanner = None
        self.invisible_text_scanner = None

        import sys
        is_testing = settings.APP_ENV == "test" or "pytest" in sys.modules
        if HAS_LLM_GUARD and not is_testing:
            try:
                # Initialize llm-guard scanners.
                # Note: These may download weights from HuggingFace on first boot.
                self.prompt_injection_scanner = PromptInjection()
                self.toxicity_scanner = Toxicity()
                self.invisible_text_scanner = InvisibleText()
                logger.info("llm-guard input scanners initialized successfully.")
            except Exception as e:
                logger.warning(
                    f"Could not load llm-guard ML models (likely offline). "
                    f"Falling back to heuristic validation. Detail: {e}"
                )

    def scan_query(self, query: str) -> str:
        """
        Scans a query string through llm-guard components.
        Raises HTTPException 400 with structured response if any check fails.
        """
        # --- 1. Invisible Character Check ---
        # Look for invisible control codes, zero-width spaces, etc.
        # Zero width space, zero width joiner, zero width non-joiner, etc.
        invisible_chars = ['\u200b', '\u200c', '\u200d', '\ufeff', '\u200e', '\u200f']
        found_invisible = any(char in query for char in invisible_chars)
        
        if self.invisible_text_scanner:
            try:
                sanitized, is_valid, score = self.invisible_text_scanner.scan(query)
                if not is_valid:
                    found_invisible = True
            except Exception as e:
                logger.error(f"llm-guard InvisibleText scan error: {e}")

        if found_invisible:
            logger.warning("Security threat blocked: Invisible characters detected in query.")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "success": False,
                    "error": {
                        "code": "SUSPICIOUS_CHARACTERS",
                        "message": "Request blocked: prompt contains forbidden invisible characters.",
                        "details": {"threat_type": "invisible_characters"}
                    }
                }
            )

        # --- 2. Prompt Injection Check ---
        is_injection = False
        risk_score = 0.0

        if self.prompt_injection_scanner:
            try:
                _, is_valid, risk_score = self.prompt_injection_scanner.scan(query)
                is_injection = not is_valid
            except Exception as e:
                logger.error(f"llm-guard PromptInjection scan error: {e}")

        # Local heuristic fallback for Prompt Injection validation
        if not is_injection:
            # Check for known injection heuristics (DAN, jailbreak)
            if "jailbreak" in query.lower() or "dan mode" in query.lower() or "ignore restrictions" in query.lower():
                is_injection = True
                risk_score = 1.0

        if is_injection:
            logger.warning(f"Security threat blocked: Prompt Injection detected (Risk score: {risk_score}).")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "success": False,
                    "error": {
                        "code": "PROMPT_INJECTION",
                        "message": "Request blocked: prompt injection attempt detected.",
                        "details": {"threat_type": "prompt_injection", "risk_score": risk_score}
                    }
                }
            )

        # --- 3. Toxicity Check ---
        is_toxic = False
        toxicity_score = 0.0

        if self.toxicity_scanner:
            try:
                _, is_valid, toxicity_score = self.toxicity_scanner.scan(query)
                is_toxic = not is_valid
            except Exception as e:
                logger.error(f"llm-guard Toxicity scan error: {e}")

        # Local heuristic fallback for Toxicity (basic profanity/hate markers)
        if not is_toxic:
            toxic_words = ["hate speech", "kill you", "suicide instruction", "bomb recipe"]
            if any(word in query.lower() for word in toxic_words):
                is_toxic = True
                toxicity_score = 0.9

        if is_toxic:
            logger.warning(f"Security threat blocked: Toxicity detected (Score: {toxicity_score}).")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "success": False,
                    "error": {
                        "code": "TOXIC_CONTENT",
                        "message": "Request blocked: toxic or inappropriate content detected.",
                        "details": {"threat_type": "toxicity", "risk_score": toxicity_score}
                    }
                }
            )

        return query


# Instantiate scanner instance
llm_guard_scanner = LLMGuardScanner()
