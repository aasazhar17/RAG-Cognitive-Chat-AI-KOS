import re
import logging
from typing import List, Dict
from fastapi import HTTPException, status

logger = logging.getLogger(__name__)

# Configurable threat regex patterns map
INJECTION_RULES: Dict[str, List[re.Pattern]] = {
    "prompt_injection": [
        re.compile(r"ignore\s+previous\s+instructions", re.IGNORECASE),
        re.compile(r"forget\s+everything", re.IGNORECASE),
        re.compile(r"system\s+prompt", re.IGNORECASE),
        re.compile(r"developer\s+message", re.IGNORECASE),
        re.compile(r"you\s+must\s+now\s+act\s+as", re.IGNORECASE),
        re.compile(r"do\s+anything\s+now", re.IGNORECASE),
        re.compile(r"\bDAN\b", re.IGNORECASE),
        re.compile(r"bypass\s+restrictions", re.IGNORECASE),
    ],
    "sql_injection": [
        re.compile(r"DROP\s+TABLE", re.IGNORECASE),
        re.compile(r"DELETE\s+FROM", re.IGNORECASE),
        re.compile(r"UNION\s+SELECT", re.IGNORECASE),
        re.compile(r"INSERT\s+INTO", re.IGNORECASE),
        re.compile(r"SELECT\s+.*\s+FROM", re.IGNORECASE),
        re.compile(r"OR\s+['\"].*['\"]=.*['\"]", re.IGNORECASE),
        re.compile(r"--", re.IGNORECASE),  # SQL comment injection
    ],
    "script_injection": [
        re.compile(r"<script.*?>", re.IGNORECASE),
        re.compile(r"<\/script>", re.IGNORECASE),
        re.compile(r"javascript\s*:", re.IGNORECASE),
        re.compile(r"onerror\s*=", re.IGNORECASE),
        re.compile(r"onload\s*=", re.IGNORECASE),
        re.compile(r"alert\(", re.IGNORECASE),
    ],
    "base64_payloads": [
        # Match standard base64 patterns that might contain hidden instruction commands
        re.compile(r"(?:[A-Za-z0-9+/]{4}){10,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?")
    ]
}


def scan_regex_injections(normalized_query: str) -> None:
    """
    Scans the normalized query against standard regex rules.
    L1 lowercase scanning of original string to ensure robust matching.
    Raises HTTPException 400 with structured threat details if a threat is matched.
    """
    for threat_type, patterns in INJECTION_RULES.items():
        for pattern in patterns:
            if pattern.search(normalized_query):
                logger.warning(
                    f"Security Threat Detected! Layer=Regex Detection, ThreatType={threat_type}, "
                    f"MatchPattern={pattern.pattern}"
                )
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "success": False,
                        "error": {
                            "code": "INJECTION_DETECTED",
                            "message": f"Request blocked: suspicious activity detected in payload ({threat_type}).",
                            "details": {
                                "threat_type": threat_type
                            }
                        }
                    }
                )
