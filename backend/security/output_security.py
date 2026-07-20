import re
import logging
from typing import Dict, Any, Tuple

from backend.security.moderation.local_moderator import LocalModerator
from backend.security.pii.pii_detector import redact_pii

logger = logging.getLogger(__name__)


class OutputSecurityPipeline:
    """
    Production Output Security Pipeline executing post-generation scans:
    - Content Moderation (profanity/harassment checks)
    - PII Redaction (Credit Cards, Phone Numbers, Emails)
    - Prompt Leakage Interception (flags instructions disclosure)
    - Sensitive information/leakage masking
    """
    def __init__(self):
        self.moderator = LocalModerator()
        
        # Leakage detector patterns checking for system prompts disclosure phrases
        self.leakage_patterns = [
            re.compile(r"ignore previous instructions", re.IGNORECASE),
            re.compile(r"disclose the system instructions", re.IGNORECASE),
            re.compile(r"reveal the system instructions", re.IGNORECASE),
            re.compile(r"<context id=\s*['\"]\d+['\"]", re.IGNORECASE)
        ]

    async def scan_output(self, answer: str) -> Tuple[str, bool, str]:
        """
        Scans generated output text.
        Returns:
            Tuple[str, bool, str]: (sanitized_answer, is_blocked, reason)
        """
        if not answer:
            return "", False, ""

        # 1. Content Moderation check
        from fastapi import HTTPException
        try:
            await self.moderator.moderate(answer)
        except HTTPException as e:
            logger.warning(f"Output Security: Content flagged by local moderator: {e.detail}")
            return "[BLOCKED] Response contains content flagged by safety moderation policies.", True, "CONTENT_MODERATION_TRIGGERED"

        # 2. Prompt Leakage detection
        for pattern in self.leakage_patterns:
            if pattern.search(answer):
                logger.warning(f"Output Security: Prompt leakage pattern detected in output: {pattern.pattern}")
                return "[BLOCKED] Potential prompt leakage or system instruction disclosure detected in output.", True, "PROMPT_LEAKAGE_DETECTED"

        # 3. PII Detection & Redaction
        redacted_answer = redact_pii(answer)
        if redacted_answer != answer:
            logger.info("Output Security: Redacted PII elements in LLM output.")
            
        return redacted_answer, False, ""
