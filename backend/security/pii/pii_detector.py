import re
import logging
from typing import Dict

logger = logging.getLogger(__name__)

# Compile regex checks for various Personal Identifiable Information (PII) categories
PII_PATTERNS: Dict[str, re.Pattern] = {
    "email": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b"
    ),
    "phone": re.compile(
        r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
    ),
    "credit_card": re.compile(
        r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{15,16}\b"
    ),
    "pan": re.compile(
        r"\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b"
    ),
    "aadhaar": re.compile(
        r"\b[2-9]{1}[0-9]{3}[-\s]?[0-9]{4}[-\s]?[0-9]{4}\b"
    ),
    "ip_address": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b"
    )
}


def redact_pii(text: str) -> str:
    """
    Scans the input text for PII patterns (Email, Phone, CC, PAN, Aadhaar, IP)
    and replaces them with '[REDACTED]'.
    Logs occurrences without leaking the actual PII content.
    """
    redacted_text = text
    for pii_type, pattern in PII_PATTERNS.items():
        matches = pattern.findall(redacted_text)
        if matches:
            logger.info(f"PII Detected and Redacted: Type={pii_type}, Count={len(matches)}")
            redacted_text = pattern.sub("[REDACTED]", redacted_text)
            
    return redacted_text
